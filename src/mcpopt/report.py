"""Run reports and paper figures (plan §7, §8.2).

Every figure and table in the paper is generated here, never hand-made, so they
regenerate when the data changes and a stale figure cannot survive a rerun.

One rule is enforced rather than remembered: **opt-dev numbers never appear in a
report meant for publication.** opt-dev is where the acceptance gate measures, so
reporting it would be reporting the training signal. ``ReportScope.PAPER``
refuses to emit them.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from .metrics import BootstrapResult, MetricSet, estimate_tokens, tokens_per_point


class ReportScope(StrEnum):
    #: Everything, including opt-dev. For debugging a run.
    DIAGNOSTIC = "diagnostic"
    #: Holdout and synthetic-test only. What the paper is allowed to see.
    PAPER = "paper"


class DevLeak(RuntimeError):
    """opt-dev numbers were requested in a paper report. They are the training signal."""


DEV_SPLIT_NAMES = frozenset({"opt-dev", "dev", "opt_dev"})


@dataclass
class ConditionResult:
    """One (condition, split) measurement."""

    name: str
    split: str
    metrics: MetricSet
    description_tokens: int = 0


def check_scope(results: Sequence[ConditionResult], scope: ReportScope) -> None:
    if scope is not ReportScope.PAPER:
        return
    leaked = sorted({r.split for r in results if r.split in DEV_SPLIT_NAMES})
    if leaked:
        raise DevLeak(
            f"paper report requested with opt-dev results ({leaked}); "
            "opt-dev is where the acceptance gate measures and cannot be reported"
        )


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #


def main_table(
    results: Sequence[ConditionResult],
    bootstraps: Mapping[str, BootstrapResult] | None = None,
    scope: ReportScope = ReportScope.PAPER,
) -> str:
    """Table 3: per-condition metrics with CIs. Every cell traceable to a logged run."""
    check_scope(results, scope)
    bootstraps = bootstraps or {}

    header = "| Condition | Split | Selection | Argument | Calls | Unnecessary | n |"
    sep = "|---|---|---|---|---|---|---|"
    rows = []
    for r in results:
        m = r.metrics
        boot = bootstraps.get(f"{r.name}:{r.split}")
        sel = f"{m.selection_accuracy * 100:.1f}"
        if boot is not None:
            sel += f" ({boot.format()})"
        rows.append(
            f"| {r.name} | {r.split} | {sel} | {m.argument_accuracy * 100:.1f} | "
            f"{m.calls_to_completion:.2f} | {m.unnecessary_call_rate * 100:.1f} | {m.n} |"
        )
    return "\n".join([header, sep, *rows])


def transfer_matrix(
    deltas: Mapping[str, Mapping[str, BootstrapResult]],
) -> str:
    """Figure 3 as a table: rows are eval models, columns servers, cells selection deltas."""
    servers = sorted({s for row in deltas.values() for s in row})
    header = "| Eval model | " + " | ".join(servers) + " |"
    sep = "|" + "---|" * (len(servers) + 1)
    rows = []
    for model in sorted(deltas):
        cells = [deltas[model][s].format() if s in deltas[model] else "-" for s in servers]
        rows.append(f"| {model} | " + " | ".join(cells) + " |")
    return "\n".join([header, sep, *rows])


def edit_taxonomy_table(log_rows: Sequence[Mapping[str, Any]]) -> str:
    """Table 4: which edit types moved which metric, from the gate log.

    Built from every candidate, rejected included. The rejections are half the
    signal: they say what kind of edit does not work.
    """
    header = "| Round | Cluster | Mode | Accepted | Selection | Argument | Reason |"
    sep = "|---|---|---|---|---|---|---|"
    rows = []
    for r in log_rows:
        d = r.get("deltas") or {}
        sel = f"{d['selection']:+.1f}" if "selection" in d else "-"
        arg = f"{d['argument']:+.1f}" if "argument" in d else "-"
        rows.append(
            f"| {r.get('round', '-')} | {r.get('cluster', '-')} | {r.get('mode', '-')} | "
            f"{'yes' if r.get('accepted') else 'no'} | {sel} | {arg} | {r.get('reason', '')} |"
        )
    return "\n".join([header, sep, *rows])


def eval_set_table(stats: Mapping[str, Mapping[str, Any]]) -> str:
    """Table 1: per-server eval set composition and flag rate."""
    header = "| Server | Tasks | Easy | Med | Hard | Distractors | Flagged | Tier-C |"
    sep = "|---|---|---|---|---|---|---|---|"
    rows = []
    for server in sorted(stats):
        s = stats[server]
        rows.append(
            f"| {server} | {s.get('total', 0)} | {s.get('easy', 0)} | {s.get('med', 0)} | "
            f"{s.get('hard', 0)} | {s.get('distractors', 0)} | "
            f"{s.get('flag_rate', 0.0) * 100:.1f}% | {s.get('tier_c', 0)} |"
        )
    return "\n".join([header, sep, *rows])


# --------------------------------------------------------------------------- #
# Before/after diffs and length pressure
# --------------------------------------------------------------------------- #


def description_diff(
    baseline: Mapping[str, str], optimized: Mapping[str, str]
) -> list[dict[str, Any]]:
    """Every changed description, with its token cost. The paper's case studies."""
    out = []
    for name in sorted(set(baseline) | set(optimized)):
        before = baseline.get(name, "")
        after = optimized.get(name, before)
        if before == after:
            continue
        out.append(
            {
                "tool": name,
                "before": before,
                "after": after,
                "tokens_before": estimate_tokens(before),
                "tokens_after": estimate_tokens(after),
            }
        )
    return out


def length_pressure(
    baseline: Mapping[str, str], optimized: Mapping[str, str], selection_delta: float
) -> dict[str, Any]:
    """Answers "did the descriptions just get longer" with a number."""
    before = sum(estimate_tokens(t) for t in baseline.values())
    after = sum(estimate_tokens(t) for t in optimized.values())
    return {
        "tokens_before": before,
        "tokens_after": after,
        "tokens_added": after - before,
        "selection_delta": selection_delta,
        "tokens_per_point": tokens_per_point(selection_delta, before, after),
    }


# --------------------------------------------------------------------------- #
# Curves
# --------------------------------------------------------------------------- #


def optimization_curve_data(curve: Sequence[float], accepted_rounds: Sequence[int]) -> dict:
    """Figure 2: opt-dev accuracy by round with accepted-rewrite markers.

    Emitted as data, not a rendered chart, so the plotting layer stays swappable
    and the numbers behind a figure are always inspectable.
    """
    return {
        "rounds": list(range(len(curve))),
        "selection_accuracy": list(curve),
        "accepted_at": list(accepted_rounds),
    }


# --------------------------------------------------------------------------- #
# Assembly
# --------------------------------------------------------------------------- #


def markdown_report(
    title: str,
    results: Sequence[ConditionResult],
    bootstraps: Mapping[str, BootstrapResult] | None = None,
    diffs: Sequence[Mapping[str, Any]] | None = None,
    log_rows: Sequence[Mapping[str, Any]] | None = None,
    length: Mapping[str, Any] | None = None,
    notes: Sequence[str] | None = None,
    scope: ReportScope = ReportScope.DIAGNOSTIC,
) -> str:
    check_scope(results, scope)
    parts = [
        f"# {title}",
        "",
        f"Scope: `{scope}`",
        "",
        "## Results",
        "",
        main_table(results, bootstraps, scope),
    ]

    if length:
        tpp = length.get("tokens_per_point")
        parts += [
            "",
            "## Length pressure",
            "",
            f"- Description tokens: {length['tokens_before']} -> {length['tokens_after']} "
            f"({length['tokens_added']:+d})",
            f"- Tokens per point of selection accuracy: "
            f"{'n/a (no gain)' if tpp is None else f'{tpp:.1f}'}",
        ]

    if diffs:
        parts += ["", "## Description changes", ""]
        for d in diffs:
            parts += [
                f"### {d['tool']}",
                "",
                f"**Before** ({d['tokens_before']} tokens): {d['before']}",
                "",
                f"**After** ({d['tokens_after']} tokens): {d['after']}",
                "",
            ]

    if log_rows:
        parts += ["", "## Candidate log", "", edit_taxonomy_table(log_rows)]

    if notes:
        parts += ["", "## Notes", ""] + [f"- {n}" for n in notes]

    return "\n".join(parts) + "\n"


def html_report(markdown: str, title: str = "mcpopt report") -> str:
    """Minimal self-contained HTML. No CDN, so a report opens offline years later."""
    body = markdown.replace("&", "&amp;").replace("<", "&lt;")
    return f"""<!doctype html>
<html><head><meta charset="utf-8"><title>{title}</title>
<style>
body {{ font: 15px/1.6 ui-monospace, SFMono-Regular, Menlo, monospace;
       max-width: 60rem; margin: 3rem auto; padding: 0 1.5rem; color: #1a1a1a; }}
pre {{ white-space: pre-wrap; }}
</style></head><body><pre>{body}</pre></body></html>
"""


def write_report(
    path: str | Path,
    markdown: str,
    also_html: bool = True,
) -> list[Path]:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(markdown, encoding="utf-8")
    written = [p]
    if also_html:
        h = p.with_suffix(".html")
        h.write_text(html_report(markdown), encoding="utf-8")
        written.append(h)
    return written


def write_log_jsonl(path: str | Path, rows: Sequence[Mapping[str, Any]]) -> Path:
    """The candidate log as JSONL. The source of truth behind Table 4."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, default=str) + "\n")
    return p
