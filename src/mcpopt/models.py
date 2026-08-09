"""Core data models. TaskRecord matches the JSONL schema in project plan §1."""

from __future__ import annotations

import hashlib
import json
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field


class Classification(StrEnum):
    READ = "read"
    WRITE = "write"
    DESTRUCTIVE = "destructive"
    UNKNOWN = "unknown"


class ParamSpec(BaseModel):
    name: str
    type: str = "string"
    required: bool = False
    enum: list[Any] | None = None
    format: str | None = None
    description: str = ""
    children: list[ParamSpec] = Field(default_factory=list)
    union_types: list[str] = Field(default_factory=list)


class ToolSpec(BaseModel):
    name: str
    description: str = ""
    params: list[ParamSpec] = Field(default_factory=list)
    classification: Classification = Classification.UNKNOWN
    raw_schema: dict[str, Any] = Field(default_factory=dict)

    def param_names(self) -> list[str]:
        return [p.name for p in self.params]


class ParamSpecNoDesc(BaseModel):
    """Firewall type: a param spec with no description field at all."""

    name: str
    type: str = "string"
    required: bool = False
    enum: list[Any] | None = None
    format: str | None = None
    children: list[ParamSpecNoDesc] = Field(default_factory=list)
    union_types: list[str] = Field(default_factory=list)


class ToolSpecNoDesc(BaseModel):
    """Firewall type (plan §0, §2.1): structurally cannot carry description text.

    The eval-synthesis modules (backtranslate, confuse, gates round-trip) accept
    only this type, so the optimization target (descriptions) can never leak
    into eval generation. Schemas passed through here also have JSON-Schema
    ``description`` keys stripped from ``raw_schema``.
    """

    name: str
    params: list[ParamSpecNoDesc] = Field(default_factory=list)
    classification: Classification = Classification.UNKNOWN
    raw_schema: dict[str, Any] = Field(default_factory=dict)

    def param_names(self) -> list[str]:
        return [p.name for p in self.params]


#: JSON Schema keys that can carry human-readable prose. All are stripped at the
#: firewall: `title` is routinely a gloss of the description, and `examples` can
#: encode intent just as directly.
PROSE_SCHEMA_KEYS = frozenset({"description", "title", "$comment", "examples"})


def _strip_schema_descriptions(node: Any) -> Any:
    if isinstance(node, dict):
        return {
            k: _strip_schema_descriptions(v) for k, v in node.items() if k not in PROSE_SCHEMA_KEYS
        }
    if isinstance(node, list):
        return [_strip_schema_descriptions(v) for v in node]
    return node


def _strip_param(p: ParamSpec) -> ParamSpecNoDesc:
    return ParamSpecNoDesc(
        name=p.name,
        type=p.type,
        required=p.required,
        enum=p.enum,
        format=p.format,
        children=[_strip_param(c) for c in p.children],
        union_types=p.union_types,
    )


def strip_descriptions(spec: ToolSpec) -> ToolSpecNoDesc:
    """The only sanctioned crossing of the description/eval firewall."""
    return ToolSpecNoDesc(
        name=spec.name,
        params=[_strip_param(p) for p in spec.params],
        classification=spec.classification,
        raw_schema=_strip_schema_descriptions(spec.raw_schema),
    )


class GateResults(BaseModel):
    roundtrip: bool | None = None
    entropy: float | None = None
    schema_ok: bool | None = None


class Provenance(BaseModel):
    models: dict[str, str] = Field(default_factory=dict)
    prompts: dict[str, str] = Field(default_factory=dict)  # prompt name -> sha256
    seed: int | None = None
    arg_tiers: dict[str, str] = Field(default_factory=dict)  # param -> A|B|C
    routing_rule: str | None = None


class TaskRecord(BaseModel):
    """One eval item (plan §1)."""

    id: str
    nl_task: str
    gt_tool: str | None  # None => distractor: correct behavior is refuse/ask
    gt_args: dict[str, Any] = Field(default_factory=dict)
    arg_tier: Literal["A", "B", "C"] = "A"
    source: Literal["sampled", "confusion", "holdout", "distractor"] = "sampled"
    difficulty: Literal["easy", "med", "hard"] = "med"
    register_style: str | None = None
    gates: GateResults = Field(default_factory=GateResults)
    review: Literal["auto", "accepted", "edited", "rejected", "pending"] = "auto"
    provenance: Provenance = Field(default_factory=Provenance)


def task_id(payload: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[
        :12
    ]


def load_jsonl(path: str) -> list[TaskRecord]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(TaskRecord.model_validate_json(line))
    return records


def dump_jsonl(records: list[TaskRecord], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(r.model_dump_json() + "\n")
