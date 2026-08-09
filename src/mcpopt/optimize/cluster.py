"""Failure clustering (plan §5.1).

A rewrite should answer a recurring failure, not an anecdote. Failures are keyed
by signature so the same confusion seen twenty times becomes one cluster with
weight twenty, and clusters are ranked by frequency x severity.

Selection errors outrank argument errors: picking the wrong tool wastes the whole
turn, while wrong arguments at least got the intent right.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field

from ..harness import Trace
from ..metrics import TaskOutcome

SELECTION_SEVERITY = 2.0
ARGUMENT_SEVERITY = 1.0


@dataclass
class Failure:
    outcome: TaskOutcome
    trace: Trace | None = None

    @property
    def kind(self) -> str:
        return "selection" if not self.outcome.selection_correct else "argument"


@dataclass
class Cluster:
    """A recurring failure signature and the evidence for it."""

    kind: str  # "selection" | "argument"
    key: tuple[str, ...]
    failures: list[Failure] = field(default_factory=list)

    @property
    def size(self) -> int:
        return len(self.failures)

    @property
    def severity(self) -> float:
        return SELECTION_SEVERITY if self.kind == "selection" else ARGUMENT_SEVERITY

    @property
    def rank(self) -> float:
        return self.size * self.severity

    @property
    def tools(self) -> tuple[str, ...]:
        """The tools this cluster implicates, for pair-wise rewriting."""
        if self.kind == "selection":
            return self.key
        return (self.key[0],)

    def label(self) -> str:
        if self.kind == "selection":
            return f"{self.key[0]} -> {self.key[1]}"
        return f"{self.key[0]}.{self.key[1]}"

    def sample_failures(self, n: int = 5) -> list[Failure]:
        return self.failures[:n]

    def transcripts(self, n: int = 5) -> list[str]:
        out = []
        for f in self.sample_failures(n):
            emitted = f.trace.summary() if f.trace else str(f.outcome.emitted_args)
            out.append(f"wanted {f.outcome.gt_tool}({f.outcome.gt_args}); got {emitted}")
        return out


def failure_signature(outcome: TaskOutcome) -> tuple[str, tuple[str, ...]] | None:
    """The key a failure clusters on, or None if the task succeeded.

    Selection errors key on the ordered (wanted, chosen) pair, because that pair
    is exactly what a pair-wise rewrite addresses. Argument errors key on
    (tool, param), since the fix is per-parameter wording.
    """
    if outcome.is_distractor:
        return (
            ("selection", ("<refuse>", outcome.first_tool or "<none>"))
            if (outcome.made_any_call)
            else None
        )

    if not outcome.selection_correct:
        return "selection", (outcome.gt_tool or "<none>", outcome.first_tool or "<none>")

    if not outcome.args_correct:
        param = _first_divergent_param(outcome)
        return "argument", (outcome.gt_tool or "<none>", param)

    return None


def _first_divergent_param(outcome: TaskOutcome) -> str:
    """Which parameter the model got wrong. Deterministic so clusters stay stable."""
    from ..metrics import normalize_value

    expected, actual = outcome.gt_args, outcome.emitted_args
    for key in sorted(set(expected) | set(actual)):
        if normalize_value(expected.get(key)) != normalize_value(actual.get(key)):
            return key
    return "<unknown>"


def cluster_failures(
    outcomes: Sequence[TaskOutcome],
    traces: dict[str, Trace] | None = None,
) -> list[Cluster]:
    """Group failures by signature and rank by frequency x severity."""
    traces = traces or {}
    grouped: dict[tuple[str, tuple[str, ...]], Cluster] = {}

    for o in outcomes:
        sig = failure_signature(o)
        if sig is None:
            continue
        kind, key = sig
        cluster = grouped.setdefault((kind, key), Cluster(kind=kind, key=key))
        cluster.failures.append(Failure(outcome=o, trace=traces.get(o.task_id)))

    return sorted(grouped.values(), key=lambda c: (-c.rank, c.label()))


def successes_for(
    tool: str, outcomes: Sequence[TaskOutcome], traces: dict[str, Trace] | None = None, n: int = 3
) -> list[str]:
    """Working examples for a tool, so a rewrite does not break what already works."""
    traces = traces or {}
    out = []
    for o in outcomes:
        if o.gt_tool == tool and o.selection_correct and o.args_correct:
            out.append(f"{o.gt_tool}({o.gt_args})")
            if len(out) >= n:
                break
    return out


def neighbors_of(tool: str, clusters: Sequence[Cluster]) -> list[Cluster]:
    """Every cluster touching a tool. Drives the neighbor-regression check."""
    return [c for c in clusters if tool in c.tools]


def failure_counts_by_pair(clusters: Sequence[Cluster]) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for c in clusters:
        counts[c.label()] += c.size
    return dict(counts)
