"""Schema-driven (tool, args) sampling (plan §2, week 2).

Samples are the ground truth that back-translation turns into tasks, so every
emitted sample is validated against the tool's own schema before it is returned.
A schema-invalid sample is a bug in this module, never something to hand-patch.
"""

from __future__ import annotations

import random
from typing import Any

from jsonschema import Draft7Validator
from jsonschema import ValidationError as JSONSchemaValidationError

from .models import ParamSpec, ToolSpec

OPTIONAL_INCLUSION_P = 0.5

_WORDS = [
    "alpha", "beta", "gamma", "delta", "widget", "report", "invoice", "session",
    "cluster", "artifact", "release", "backlog", "roadmap", "incident",
]  # fmt: skip

_DOMAINS = ["example.com", "test.org", "acme.io"]


class SchemaInvalidSample(RuntimeError):
    """A generated sample failed its own schema. Fix the generator, not the sample."""


def _word(rng: random.Random) -> str:
    return rng.choice(_WORDS)


def _string_for_format(fmt: str | None, name: str, rng: random.Random) -> str:
    """Format-aware string generation, with a fallback that reads the param name.

    Names carry semantics that ``format`` often omits: a param called ``path``
    with no format should still look like a path, or back-translation produces
    tasks about nonsense values.
    """
    match fmt:
        case "date":
            return f"{rng.randint(2024, 2026)}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
        case "date-time":
            return (
                f"{rng.randint(2024, 2026)}-{rng.randint(1, 12):02d}-"
                f"{rng.randint(1, 28):02d}T{rng.randint(0, 23):02d}:00:00Z"
            )
        case "email":
            return f"{_word(rng)}@{rng.choice(_DOMAINS)}"
        case "uri" | "url":
            return f"https://{rng.choice(_DOMAINS)}/{_word(rng)}"
        case "uuid":
            return "-".join(
                "".join(rng.choice("0123456789abcdef") for _ in range(n)) for n in (8, 4, 4, 4, 12)
            )
        case "hostname":
            return rng.choice(_DOMAINS)
        case "ipv4":
            return ".".join(str(rng.randint(1, 254)) for _ in range(4))

    lname = name.lower()
    if "path" in lname or "file" in lname or "dir" in lname:
        return f"/{_word(rng)}/{_word(rng)}.txt"
    if "email" in lname:
        return f"{_word(rng)}@{rng.choice(_DOMAINS)}"
    if "url" in lname or "uri" in lname or "link" in lname:
        return f"https://{rng.choice(_DOMAINS)}/{_word(rng)}"
    if lname.endswith("_id") or lname == "id":
        return f"{_word(rng)}-{rng.randint(100, 999)}"
    if "query" in lname or "search" in lname or lname == "q":
        return f"{_word(rng)} {_word(rng)}"
    return _word(rng)


def _number(param: ParamSpec, schema: dict[str, Any], rng: random.Random) -> Any:
    lo = schema.get("minimum", schema.get("exclusiveMinimum", 1))
    hi = schema.get("maximum", schema.get("exclusiveMaximum", 100))
    if lo > hi:
        lo, hi = hi, lo
    if param.type == "integer":
        return rng.randint(int(lo), int(hi))
    return round(rng.uniform(float(lo), float(hi)), 2)


def _raw_schema_for(param: ParamSpec, parent_schema: dict[str, Any]) -> dict[str, Any]:
    return (parent_schema.get("properties") or {}).get(param.name) or {}


def _sample_param(param: ParamSpec, schema: dict[str, Any], rng: random.Random) -> Any:
    if param.enum:
        return rng.choice(param.enum)

    match param.type:
        case "boolean":
            return rng.random() < 0.5
        case "integer" | "number":
            return _number(param, schema, rng)
        case "array":
            item = param.children[0] if param.children else None
            n = rng.randint(1, 3)
            if item is None:
                return [_word(rng) for _ in range(n)]
            item_schema = schema.get("items") or {}
            return [_sample_param(item, item_schema, rng) for _ in range(n)]
        case "object":
            sub_schema = schema if schema.get("properties") else {}
            return _sample_object(param.children, sub_schema, rng)
        case "null":
            return None
        case _:
            return _string_for_format(param.format, param.name, rng)


def _sample_object(
    params: list[ParamSpec], schema: dict[str, Any], rng: random.Random
) -> dict[str, Any]:
    args: dict[str, Any] = {}
    for p in params:
        if not p.required and rng.random() >= OPTIONAL_INCLUSION_P:
            continue
        args[p.name] = _sample_param(p, _raw_schema_for(p, schema), rng)
    return args


def sample_args(spec: ToolSpec, rng: random.Random) -> dict[str, Any]:
    """One valid argument set for a tool."""
    return _sample_object(spec.params, spec.raw_schema, rng)


def sample(spec: ToolSpec, n: int = 100, seed: int | None = None) -> list[dict[str, Any]]:
    """``n`` schema-valid argument sets for one tool.

    Raises SchemaInvalidSample rather than emitting anything the server would reject.
    """
    rng = random.Random(seed)
    validator = Draft7Validator(spec.raw_schema) if spec.raw_schema else None
    out: list[dict[str, Any]] = []
    for _ in range(n):
        args = sample_args(spec, rng)
        if validator is not None:
            try:
                validator.validate(args)
            except JSONSchemaValidationError as e:
                raise SchemaInvalidSample(
                    f"{spec.name}: generated {args!r} which violates its own schema: {e.message}"
                ) from e
        out.append(args)
    return out


def sample_calls(
    specs: list[ToolSpec], n_per_tool: int = 100, seed: int | None = None
) -> list[tuple[str, dict[str, Any]]]:
    """(tool_name, args) pairs across every spec, seeded for reproducibility."""
    calls: list[tuple[str, dict[str, Any]]] = []
    for i, spec in enumerate(specs):
        tool_seed = None if seed is None else seed + i
        calls.extend((spec.name, args) for args in sample(spec, n_per_tool, tool_seed))
    return calls
