"""Provider-agnostic completion, disk cache, and budget ceiling (plan §4.1, §9).

Every module that touches an LLM takes a ``completion: CompletionFn`` argument so the
test suite runs fully offline. The default implementation routes through litellm, so
any provider works; ``mcpopt.yaml`` picks the model per role.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

DEFAULT_CACHE_DIR = Path(os.environ.get("MCPOPT_CACHE", ".cache/mcpopt"))


class CompletionFn(Protocol):
    """Signature every injected completion callable must satisfy."""

    def __call__(
        self,
        prompt: str,
        *,
        model: str = ...,
        temperature: float = ...,
        n: int = ...,
        **kwargs: Any,
    ) -> str | list[str]: ...


class BudgetExceeded(RuntimeError):
    """Raised when a run hits its ``budget_usd`` ceiling. Hard stop, not a warning."""


@dataclass
class BudgetTracker:
    limit_usd: float | None = None
    spent_usd: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def charge(self, usd: float) -> None:
        with self._lock:
            self.spent_usd += usd
            if self.limit_usd is not None and self.spent_usd > self.limit_usd:
                raise BudgetExceeded(
                    f"spent ${self.spent_usd:.2f} of ${self.limit_usd:.2f} ceiling"
                )

    def remaining(self) -> float:
        if self.limit_usd is None:
            return float("inf")
        return max(0.0, self.limit_usd - self.spent_usd)


def cache_key(model: str, prompt: str, sample: int = 0, **kwargs: Any) -> str:
    """Content address for one response.

    ``sample`` distinguishes repeated draws of the same prompt. Without it, the
    k samples the round-trip gate needs would all be cache hits on one another,
    entropy would be 0.0 for every task, and the ambiguity gate would be dead.
    """
    payload = json.dumps(
        {"model": model, "prompt": prompt, "sample": sample, **kwargs},
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(payload.encode()).hexdigest()


class DiskCache:
    """Content-addressed response cache. Makes every re-run free and every run resumable."""

    def __init__(self, root: Path | str = DEFAULT_CACHE_DIR) -> None:
        self.root = Path(root)
        self.hits = 0
        self.misses = 0

    def _path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> Any | None:
        p = self._path(key)
        if p.exists():
            self.hits += 1
            return json.loads(p.read_text(encoding="utf-8"))["response"]
        self.misses += 1
        return None

    def put(self, key: str, response: Any) -> None:
        p = self._path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"response": response}), encoding="utf-8")


def litellm_completion(
    cache: DiskCache | None = None,
    budget: BudgetTracker | None = None,
    default_model: str = "xai/grok-4",
) -> CompletionFn:
    """Build the production completion fn. Imports litellm lazily so tests stay offline."""

    cache = cache if cache is not None else DiskCache()

    def _one(model: str, prompt: str, temperature: float, sample: int, kwargs: dict) -> str:
        key = cache_key(model, prompt, sample=sample, temperature=temperature, **kwargs)
        cached = cache.get(key)
        if cached is not None:
            return cached

        import litellm

        resp = litellm.completion(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            **kwargs,
        )
        if budget is not None:
            budget.charge(_response_cost(resp))
        text = (resp.choices[0].message.content or "") if resp.choices else ""
        cache.put(key, text)
        return text

    def _fn(
        prompt: str,
        *,
        model: str | None = None,
        temperature: float = 0.0,
        n: int = 1,
        **kwargs: Any,
    ) -> str | list[str]:
        model = model or default_model
        if n <= 1:
            return _one(model, prompt, temperature, 0, kwargs)

        # Draw the k samples as k separate calls rather than one n=k call.
        # Providers disagree about whether they honor n, and one that quietly
        # returns a single choice would make entropy 0.0 for every task and
        # send the whole eval set through the round-trip gate as a failure.
        # Separate calls cost the same and cannot fail that way.
        return [_one(model, prompt, temperature, i, kwargs) for i in range(n)]

    return _fn


def _response_cost(resp: Any) -> float:
    try:
        import litellm

        return float(litellm.completion_cost(completion_response=resp) or 0.0)
    except Exception:  # noqa: BLE001 - cost accounting must never break a run
        return 0.0


def first_text(result: str | list[str]) -> str:
    return result[0] if isinstance(result, list) else result


def parse_json_response(text: str) -> Any:
    """Extract the first JSON object/array from a model response.

    Models wrap JSON in prose and fences no matter how firmly you ask them not to.
    """
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.lstrip().startswith("json"):
            text = text.lstrip()[4:]
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    for opener, closer in (("{", "}"), ("[", "]")):
        start = text.find(opener)
        end = text.rfind(closer)
        if start != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError(f"no JSON found in response: {text[:200]!r}")


def scripted(responses: list[Any]) -> Callable[..., Any]:
    """A completion fn that replays canned responses. For tests and dry runs."""
    queue = list(responses)
    calls: list[dict[str, Any]] = []

    def _fn(prompt: str, **kwargs: Any) -> Any:
        calls.append({"prompt": prompt, **kwargs})
        return queue.pop(0) if queue else ""

    _fn.calls = calls  # type: ignore[attr-defined]
    return _fn
