"""Argument grounding, Tiers A/B/C (plan §3.1).

Sampled arguments are schema-valid but fictional. A task built on
``get_widget(id="widget-417")`` when no such widget exists teaches the eval
nothing about tool selection and everything about hallucination tolerance.
Grounding replaces fictional values with real ones where it can:

- **Tier A, self-grounding.** Execute read-only tools with permissive arguments
  and harvest the entity ids, names, paths, and dates that come back.
- **Tier B, seed file.** User-supplied real values, keyed by semantic type.
- **Tier C, synthetic.** An LLM invents a plausible value from the schema alone.
  Always tagged, and routed to human review by R4.

Resolution order is A > B > C per argument, recorded per task in provenance.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from .classify import is_executable
from .client import MCPClient, ToolCallError
from .llm import CompletionFn, first_text
from .models import ParamSpec, ToolSpec

MAX_HARVEST_CALLS = 25
PERMISSIVE_LIMIT = 20

#: Semantic type inferred from a parameter's name and format. Values harvested
#: under one semantic type are reusable for any parameter of that type, which is
#: what lets 25 read calls ground hundreds of sampled arguments.
SEMANTIC_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("path", re.compile(r"(^|_)(path|file|filename|filepath|dir|directory)($|_)")),
    ("user_id", re.compile(r"(^|_)(user|owner|author|assignee|member)(_?id)?($|_)")),
    ("repo", re.compile(r"(^|_)(repo|repository|project)($|_)")),
    ("branch", re.compile(r"(^|_)(branch|ref|revision|sha|commit)($|_)")),
    ("channel", re.compile(r"(^|_)(channel|room|conversation)(_?id)?($|_)")),
    ("email", re.compile(r"(^|_)e?mail($|_)")),
    ("url", re.compile(r"(^|_)(url|uri|link|href)($|_)")),
    ("date", re.compile(r"(^|_)(date|since|until|before|after|created|updated|at)($|_)")),
    ("query", re.compile(r"(^|_)(query|q|search|term|keyword)($|_)")),
    ("id", re.compile(r"(^|_)id($|_)|_id$")),
    ("name", re.compile(r"(^|_)(name|title|label)($|_)")),
)

FORMAT_TO_SEMANTIC = {
    "email": "email",
    "uri": "url",
    "url": "url",
    "date": "date",
    "date-time": "date",
    "uuid": "id",
    "hostname": "url",
}


def semantic_type(param: ParamSpec) -> str:
    """Infer a semantic type from format first, then the parameter name."""
    if param.format and param.format in FORMAT_TO_SEMANTIC:
        return FORMAT_TO_SEMANTIC[param.format]
    lname = param.name.lower()
    for sem, pattern in SEMANTIC_PATTERNS:
        if pattern.search(lname):
            return sem
    return f"{param.type}:{lname}"


@dataclass
class ValuePool:
    """Real values keyed by semantic type, with the tier each came from."""

    values: dict[str, list[Any]] = field(default_factory=lambda: defaultdict(list))
    tiers: dict[str, str] = field(default_factory=dict)

    def add(self, sem: str, value: Any, tier: str) -> None:
        if value is None or value == "":
            return
        bucket = self.values.setdefault(sem, [])
        if value not in bucket:
            bucket.append(value)
            self.tiers.setdefault(sem, tier)

    def get(self, sem: str, rng: Any = None) -> tuple[Any, str] | None:
        bucket = self.values.get(sem)
        if not bucket:
            return None
        value = rng.choice(bucket) if rng is not None else bucket[0]
        return value, self.tiers.get(sem, "C")

    def __len__(self) -> int:
        return sum(len(v) for v in self.values.values())


# --------------------------------------------------------------------------- #
# Tier A: self-grounding by executing read-only tools
# --------------------------------------------------------------------------- #

_ID_KEY = re.compile(r"(^|_)id$|^id$|_id$", re.IGNORECASE)


def permissive_args(spec: ToolSpec) -> dict[str, Any]:
    """The least committal argument set that still satisfies the schema.

    Empty queries and small limits: the goal is to see *some* real entities, not
    to exercise the tool.
    """
    args: dict[str, Any] = {}
    for p in spec.params:
        if not p.required:
            continue
        if p.enum:
            args[p.name] = p.enum[0]
        elif p.type in ("integer", "number"):
            args[p.name] = 1
        elif p.type == "boolean":
            args[p.name] = False
        elif p.type == "array":
            args[p.name] = []
        elif p.type == "object":
            args[p.name] = {}
        else:
            args[p.name] = ""
    for p in spec.params:
        if p.name.lower() in ("limit", "max_results", "per_page", "count", "page_size"):
            args[p.name] = PERMISSIVE_LIMIT
    return args


def harvest_values(payload: Any, pool: ValuePool, depth: int = 0) -> None:
    """Walk a tool result and file every scalar under a semantic type."""
    if depth > 6:
        return
    if isinstance(payload, dict):
        for key, value in payload.items():
            if isinstance(value, dict | list):
                harvest_values(value, pool, depth + 1)
            elif isinstance(value, str | int | float) and not isinstance(value, bool):
                pool.add(_semantic_for_key(key), value, "A")
    elif isinstance(payload, list):
        for item in payload[:20]:
            harvest_values(item, pool, depth + 1)


def _semantic_for_key(key: str) -> str:
    lkey = key.lower()
    for sem, pattern in SEMANTIC_PATTERNS:
        if pattern.search(lkey):
            return sem
    if _ID_KEY.search(lkey):
        return "id"
    return f"string:{lkey}"


async def tier_a_harvest(
    client: MCPClient,
    specs: Sequence[ToolSpec],
    max_calls: int = MAX_HARVEST_CALLS,
) -> ValuePool:
    """Execute read-only tools with permissive args and pool what comes back.

    Only read-only tools are ever called, and the cap is a hard budget so
    grounding a large server cannot turn into an unbounded crawl. Every call is
    logged on the client for reproducibility.
    """
    pool = ValuePool()
    calls = 0
    for spec in specs:
        if calls >= max_calls:
            break
        if not is_executable(spec):
            continue
        try:
            result = await client.call_tool(spec.name, permissive_args(spec))
        except ToolCallError:
            calls += 1
            continue
        calls += 1
        harvest_values(_result_payload(result), pool)
    return pool


def _result_payload(result: Any) -> Any:
    """Pull structured content out of a CallToolResult, falling back to text."""
    import json

    structured = getattr(result, "structured_content", None) or getattr(
        result, "structuredContent", None
    )
    if structured:
        return structured
    out = []
    for block in getattr(result, "content", []) or []:
        text = getattr(block, "text", None)
        if not text:
            continue
        try:
            out.append(json.loads(text))
        except (json.JSONDecodeError, TypeError):
            out.append({"text": text})
    return out


# --------------------------------------------------------------------------- #
# Tier B: seed file
# --------------------------------------------------------------------------- #


def load_seed(path: str) -> ValuePool:
    """Read a ``seed.yaml`` mapping semantic types to real values."""
    import yaml

    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    pool = ValuePool()
    for sem, values in raw.items():
        for v in values if isinstance(values, list) else [values]:
            pool.add(str(sem), v, "B")
    return pool


# --------------------------------------------------------------------------- #
# Tier C: synthetic
# --------------------------------------------------------------------------- #

TIER_C_PROMPT = """Invent one plausible real-world value for this parameter.

Parameter: {name}
Type: {type}
Format: {format}
Tool: {tool}

Answer with the value alone, no quotes and no explanation."""


def tier_c_value(
    param: ParamSpec, tool_name: str, completion: CompletionFn, model: str | None = None
) -> Any:
    kwargs: dict[str, Any] = {"temperature": 0.7}
    if model:
        kwargs["model"] = model
    prompt = TIER_C_PROMPT.format(
        name=param.name, type=param.type, format=param.format or "none", tool=tool_name
    )
    raw = first_text(completion(prompt, **kwargs)).strip().strip("\"'")
    if param.type == "integer":
        try:
            return int(raw)
        except ValueError:
            return 1
    if param.type == "number":
        try:
            return float(raw)
        except ValueError:
            return 1.0
    return raw


# --------------------------------------------------------------------------- #
# Resolution: A > B > C
# --------------------------------------------------------------------------- #


@dataclass
class GroundedArgs:
    args: dict[str, Any]
    tiers: dict[str, str]

    @property
    def worst_tier(self) -> str:
        """The tier a task inherits: the least-grounded argument in it."""
        if not self.tiers:
            return "A"
        return max(self.tiers.values())


def ground_args(
    spec: ToolSpec,
    sampled: dict[str, Any],
    pool_a: ValuePool,
    pool_b: ValuePool | None = None,
    completion: CompletionFn | None = None,
    rng: Any = None,
    model: str | None = None,
) -> GroundedArgs:
    """Replace sampled values with grounded ones, preferring A, then B, then C.

    Enums are never replaced: the schema already constrains them to real values,
    and substituting would produce a schema violation.
    """
    args: dict[str, Any] = {}
    tiers: dict[str, str] = {}
    by_name = {p.name: p for p in spec.params}

    for name, sampled_value in sampled.items():
        param = by_name.get(name)
        if param is None or param.enum or param.type in ("object", "array", "boolean"):
            args[name] = sampled_value
            tiers[name] = "A" if param is not None and param.enum else "C"
            if param is not None and param.enum:
                tiers[name] = "A"
            continue

        sem = semantic_type(param)
        hit = pool_a.get(sem, rng)
        if hit is None and pool_b is not None:
            hit = pool_b.get(sem, rng)
        if hit is not None:
            args[name] = hit[0]
            tiers[name] = hit[1]
            continue

        if completion is not None:
            args[name] = tier_c_value(param, spec.name, completion, model=model)
        else:
            args[name] = sampled_value
        tiers[name] = "C"

    return GroundedArgs(args=args, tiers=tiers)
