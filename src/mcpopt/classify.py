"""Read/write/destructive classification (plan §2, week 2).

Three passes, in increasing cost and decreasing frequency:

1. Verb heuristics on the tool name. Cheap, covers most of the surface.
2. An LLM pass over the schema for names the heuristics cannot resolve.
3. User overrides from ``mcpopt.yaml``, which win unconditionally.

The classification is load-bearing for safety, not just for reporting: a tool
classified destructive is never executed anywhere in the pipeline.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any

from .llm import CompletionFn, first_text
from .models import Classification, ToolSpec

READ_VERBS = {
    "get", "list", "search", "read", "fetch", "find", "query", "show", "view",
    "describe", "inspect", "count", "check", "lookup", "browse", "download",
    "resolve", "diff", "status", "head", "stat", "exists", "watch",
}  # fmt: skip

WRITE_VERBS = {
    "create", "update", "send", "write", "post", "add", "set", "put", "patch",
    "append", "insert", "upload", "edit", "modify", "rename", "move", "copy",
    "comment", "assign", "merge", "push", "publish", "invite", "schedule",
}  # fmt: skip

DESTRUCTIVE_VERBS = {
    "delete", "drop", "remove", "destroy", "purge", "truncate", "wipe", "erase",
    "revoke", "kill", "terminate", "uninstall", "clear", "reset", "prune",
}  # fmt: skip

_SPLIT = re.compile(r"[^a-z0-9]+")


def _tokens(name: str) -> list[str]:
    # snake_case, kebab-case, and camelCase all split into the same token stream.
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name)
    return [t for t in _SPLIT.split(spaced.lower()) if t]


def heuristic_classify(name: str) -> Classification:
    """Verb-based first pass. Returns UNKNOWN when no verb token is recognized.

    Destructive wins over write, and write over read, so ``delete_or_archive``
    and ``update_and_delete`` both land on the safe side.
    """
    toks = set(_tokens(name))
    if toks & DESTRUCTIVE_VERBS:
        return Classification.DESTRUCTIVE
    if toks & WRITE_VERBS:
        return Classification.WRITE
    if toks & READ_VERBS:
        return Classification.READ
    return Classification.UNKNOWN


CLASSIFY_PROMPT = """Classify this tool by its side effects.

read: only observes state, safe to call repeatedly with no consequence.
write: creates or modifies state, but the change is recoverable.
destructive: deletes or irreversibly changes state.

Tool name: {name}
Parameters: {params}

Answer with exactly one word: read, write, or destructive."""


def llm_classify(
    spec: ToolSpec, completion: CompletionFn, model: str | None = None
) -> Classification:
    """Second pass for names the heuristics could not resolve.

    Note the prompt receives the schema, not the description. That is not the
    firewall (classification is not eval generation), but it keeps the signal
    honest: a description that lies about side effects should not be believed.
    """
    params = ", ".join(f"{p.name}:{p.type}" for p in spec.params) or "none"
    prompt = CLASSIFY_PROMPT.format(name=spec.name, params=params)
    kwargs: dict[str, Any] = {"temperature": 0.0}
    if model:
        kwargs["model"] = model
    answer = first_text(completion(prompt, **kwargs)).strip().lower()
    for cls in (Classification.DESTRUCTIVE, Classification.WRITE, Classification.READ):
        if cls.value in answer:
            return cls
    return Classification.UNKNOWN


def classify(
    specs: Iterable[ToolSpec],
    completion: CompletionFn | None = None,
    overrides: Mapping[str, str] | None = None,
    model: str | None = None,
) -> list[ToolSpec]:
    """Classify every spec in place and return the list.

    Anything still UNKNOWN after all three passes is treated as WRITE, because an
    unclassifiable tool is not a tool you want the pipeline executing.
    """
    overrides = overrides or {}
    out: list[ToolSpec] = []
    for spec in specs:
        cls = heuristic_classify(spec.name)
        if cls is Classification.UNKNOWN and completion is not None:
            cls = llm_classify(spec, completion, model=model)
        if spec.name in overrides:
            cls = Classification(overrides[spec.name])
        spec.classification = cls if cls is not Classification.UNKNOWN else Classification.WRITE
        out.append(spec)
    return out


def is_executable(spec: ToolSpec) -> bool:
    """Only read-only tools may ever be executed by mcpopt."""
    return spec.classification is Classification.READ


def executable(specs: Iterable[ToolSpec]) -> list[ToolSpec]:
    return [s for s in specs if is_executable(s)]
