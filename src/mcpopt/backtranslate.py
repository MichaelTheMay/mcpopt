"""Ground-truth-first back-translation (plan §3.2).

Given a tool call that is known to be correct, generate the user request that
would produce it. The direction matters: generating tasks first and labeling them
afterwards makes the label a guess, while generating from a known-correct call
makes the label free.

**This module is behind the firewall.** Its signatures accept ``ToolSpecNoDesc``,
which structurally cannot carry description text. If descriptions reached
generation, the eval would be scoring the very thing the optimizer edits.

The generation matrix is enforced in code, one task per cell, because freeform
generation produces a pile of tasks that all sound the same.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from .llm import CompletionFn, first_text
from .models import Provenance, TaskRecord, ToolSpecNoDesc, task_id
from .prompts import load as load_prompt

REGISTERS = ("terse", "verbose", "typo", "indirect")
ARG_COMPLETENESS = ("all_args_stated", "one_arg_implicit")

BACKTRANSLATE_TEMPERATURE = 0.9


@dataclass(frozen=True)
class MatrixCell:
    """One cell of the register x arg-completeness matrix."""

    register: str
    completeness: str

    @property
    def label(self) -> str:
        return f"{self.register}/{self.completeness}"


def generation_matrix() -> list[MatrixCell]:
    """Every (register, arg-completeness) pair. One task per cell, per call."""
    return [MatrixCell(r, c) for r, c in itertools.product(REGISTERS, ARG_COMPLETENESS)]


def pick_implicit_arg(args: dict[str, Any], cell: MatrixCell, rng: Any) -> str | None:
    """Which argument the request should leave unstated, if any.

    An implicit argument is what makes a task test description quality rather
    than transcription: the agent has to infer the value from context.
    """
    if cell.completeness == "all_args_stated" or not args:
        return None
    return rng.choice(sorted(args))


def build_prompt(
    spec_no_desc: ToolSpecNoDesc,
    args: dict[str, Any],
    cell: MatrixCell,
    implicit_arg: str | None,
) -> str:
    """Render backtranslate.v1. Takes ToolSpecNoDesc; there is no way to pass a description."""
    import json

    return load_prompt("backtranslate.v1").render(
        schema_no_desc=spec_no_desc.model_dump_json(),
        tool=spec_no_desc.name,
        args=json.dumps(args, default=str),
        register=cell.register,
        implicit_arg=implicit_arg or "none",
    )


def backtranslate_one(
    spec_no_desc: ToolSpecNoDesc,
    args: dict[str, Any],
    cell: MatrixCell,
    completion: CompletionFn,
    rng: Any,
    model: str | None = None,
    temperature: float = BACKTRANSLATE_TEMPERATURE,
) -> tuple[str, str | None]:
    """Generate one natural-language task. Returns (task_text, implicit_arg)."""
    implicit = pick_implicit_arg(args, cell, rng)
    prompt = build_prompt(spec_no_desc, args, cell, implicit)
    kwargs: dict[str, Any] = {"temperature": temperature}
    if model:
        kwargs["model"] = model
    return first_text(completion(prompt, **kwargs)).strip(), implicit


def backtranslate(
    calls: Sequence[tuple[ToolSpecNoDesc, dict[str, Any]]],
    completion: CompletionFn,
    rng: Any,
    model: str | None = None,
    arg_tiers: Sequence[dict[str, str]] | None = None,
    prompt_provenance: dict[str, str] | None = None,
    source: str = "sampled",
) -> list[TaskRecord]:
    """Turn ground-truth calls into labeled tasks, one per matrix cell.

    The label is not inferred: it is the call the task was generated from.
    """
    cells = generation_matrix()
    records: list[TaskRecord] = []

    for i, (spec, args) in enumerate(calls):
        tiers = (arg_tiers[i] if arg_tiers and i < len(arg_tiers) else None) or {}
        worst = max(tiers.values()) if tiers else "A"
        cell = cells[i % len(cells)]
        text, implicit = backtranslate_one(spec, args, cell, completion, rng, model=model)
        if not text:
            continue
        records.append(
            TaskRecord(
                id=task_id({"tool": spec.name, "args": args, "cell": cell.label, "i": i}),
                nl_task=text,
                gt_tool=spec.name,
                gt_args=args,
                arg_tier=worst,  # type: ignore[arg-type]
                source=source,  # type: ignore[arg-type]
                register_style=cell.label,
                provenance=Provenance(
                    models={"backtranslate": model or "default"},
                    prompts=prompt_provenance or {},
                    arg_tiers=tiers,
                ),
            )
        )
    return records


def matrix_coverage(records: Sequence[TaskRecord]) -> dict[str, int]:
    """How many tasks landed in each cell. Flat is the goal; skew is a bug."""
    counts: dict[str, int] = {c.label: 0 for c in generation_matrix()}
    for r in records:
        if r.register_style in counts:
            counts[r.register_style] += 1
    return counts
