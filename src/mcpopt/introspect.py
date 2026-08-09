"""Schema pull + normalization to ToolSpec (plan §2, week 1).

Handles JSON Schema variants: required arrays, enums, formats, nested objects
(recursed into ``children``), anyOf/oneOf unions (union of branches, tagged).
Missing descriptions normalize to empty string, never None.
"""

from __future__ import annotations

from typing import Any

from .models import ParamSpec, ToolSpec

_JSON_TYPES = {"string", "number", "integer", "boolean", "object", "array", "null"}


def _merge_union(branches: list[dict[str, Any]]) -> dict[str, Any]:
    """Collapse anyOf/oneOf branches into one param dict with union_types tagged."""
    types: list[str] = []
    merged: dict[str, Any] = {}
    enums: list[Any] = []
    for b in branches:
        t = b.get("type")
        if isinstance(t, list):
            types.extend(t)
        elif isinstance(t, str):
            types.append(t)
        if "enum" in b:
            enums.extend(b["enum"])
        for k, v in b.items():
            merged.setdefault(k, v)
    non_null = [t for t in types if t != "null"] or ["string"]
    merged["type"] = non_null[0]
    merged["_union_types"] = sorted(set(types))
    if enums:
        merged["enum"] = enums
    return merged


def _normalize_param(name: str, schema: dict[str, Any], required: bool) -> ParamSpec:
    if "anyOf" in schema or "oneOf" in schema:
        branches = schema.get("anyOf") or schema.get("oneOf") or []
        base = {k: v for k, v in schema.items() if k not in ("anyOf", "oneOf")}
        schema = {**_merge_union(branches), **base}

    ptype = schema.get("type", "string")
    if isinstance(ptype, list):
        schema.setdefault("_union_types", sorted(set(ptype)))
        non_null = [t for t in ptype if t != "null"]
        ptype = non_null[0] if non_null else "string"
    if ptype not in _JSON_TYPES:
        ptype = "string"

    children: list[ParamSpec] = []
    if ptype == "object":
        sub_props = schema.get("properties", {}) or {}
        sub_required = set(schema.get("required", []) or [])
        children = [
            _normalize_param(sub_name, sub_schema or {}, sub_name in sub_required)
            for sub_name, sub_schema in sub_props.items()
        ]
    elif ptype == "array":
        items = schema.get("items") or {}
        if isinstance(items, dict) and items:
            children = [_normalize_param("[items]", items, True)]

    return ParamSpec(
        name=name,
        type=ptype,
        required=required,
        enum=schema.get("enum"),
        format=schema.get("format"),
        description=schema.get("description") or "",
        children=children,
        union_types=schema.get("_union_types", []),
    )


def normalize(tool: dict[str, Any]) -> ToolSpec:
    """Normalize a raw MCP tool definition (name/description/inputSchema) to ToolSpec."""
    input_schema = tool.get("inputSchema") or tool.get("input_schema") or {}
    props = input_schema.get("properties", {}) or {}
    required = set(input_schema.get("required", []) or [])
    params = [
        _normalize_param(name, schema or {}, name in required) for name, schema in props.items()
    ]
    return ToolSpec(
        name=tool["name"],
        description=tool.get("description") or "",
        params=params,
        raw_schema=input_schema,
    )


def normalize_all(tools: list[dict[str, Any]]) -> list[ToolSpec]:
    return [normalize(t) for t in tools]
