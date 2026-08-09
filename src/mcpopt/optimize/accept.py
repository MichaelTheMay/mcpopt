"""The rewrite acceptance gate (plan §5.3, §5.5).

Not to be confused with ``gates.py``, which decides whether an eval item deserves
to exist. This decides whether a candidate rewrite earns its place.

A candidate is accepted only if, measured on opt-dev, it gains at least
``min_gain`` points of selection accuracy, degrades no metric by more than
``max_regression``, and keeps the token budget. Everything else is rejected and
the current description stands.

The gate is the load-bearing part of the whole design, which is why E3 ablates
it: with the gate off, the loop accepts its own suggestions and the result is a
self-confirming loop rather than an optimization.

**Every candidate is logged, accepted or not, with its measured deltas.** That
log is the paper's edit-taxonomy table; keeping only the winners would leave the
analysis section with no data.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ..metrics import MetricSet, TaskOutcome, compute
from .rewrite import Candidate

MIN_GAIN_POINTS = 2.0
MAX_REGRESSION_POINTS = 1.0


@dataclass
class Deltas:
    """Per-metric change in points, treatment minus baseline."""

    selection: float
    argument: float
    calls: float
    unnecessary: float

    @classmethod
    def between(cls, baseline: MetricSet, treatment: MetricSet) -> Deltas:
        return cls(
            selection=(treatment.selection_accuracy - baseline.selection_accuracy) * 100,
            argument=(treatment.argument_accuracy - baseline.argument_accuracy) * 100,
            # Fewer calls and fewer unnecessary calls are improvements, so the
            # sign is flipped to make "positive is better" hold for every field.
            calls=(baseline.calls_to_completion - treatment.calls_to_completion),
            unnecessary=(baseline.unnecessary_call_rate - treatment.unnecessary_call_rate) * 100,
        )

    def worst_regression(self) -> float:
        """Magnitude of the largest degradation across all four metrics.

        Note that ``calls`` is identically zero when the harness runs without a
        client, since a dry run never takes a second turn. In that mode the gate
        is effectively watching three metrics, not four. ``mcpopt optimize``
        connects a client so read-only tools execute and this stays live.
        """
        return max(0.0, -min(self.selection, self.argument, self.calls, self.unnecessary))

    def as_dict(self) -> dict[str, float]:
        return {
            "selection": self.selection,
            "argument": self.argument,
            "calls": self.calls,
            "unnecessary": self.unnecessary,
        }


@dataclass
class Verdict:
    """One gate decision, with the evidence. This is a row of the paper's Table 4."""

    candidate: Candidate
    accepted: bool
    reason: str
    deltas: Deltas | None = None
    neighbor_regressions: dict[str, float] = field(default_factory=dict)

    def as_row(self) -> dict[str, Any]:
        return {
            "round": self.candidate.round_index,
            "cluster": self.candidate.cluster_label,
            "mode": self.candidate.mode,
            "tools": self.candidate.tools,
            "accepted": self.accepted,
            "reason": self.reason,
            "deltas": self.deltas.as_dict() if self.deltas else None,
            "neighbor_regressions": self.neighbor_regressions,
            "violations": [v.kind for v in self.candidate.violations],
            "descriptions": self.candidate.descriptions,
        }


#: Evaluate a description set on opt-dev and return the outcomes.
EvalFn = Callable[[Mapping[str, str]], Sequence[TaskOutcome]]


def evaluate_candidate(
    candidate: Candidate,
    current: Mapping[str, str],
    baseline_outcomes: Sequence[TaskOutcome],
    eval_fn: EvalFn,
) -> tuple[Deltas, list[TaskOutcome]]:
    from .rewrite import apply_candidate

    treated = list(eval_fn(apply_candidate(current, candidate)))
    return Deltas.between(compute(baseline_outcomes), compute(treated)), treated


def neighbor_regression(
    candidate: Candidate,
    baseline_outcomes: Sequence[TaskOutcome],
    treated_outcomes: Sequence[TaskOutcome],
) -> dict[str, float]:
    """Selection-accuracy change on every other tool the edit did not target.

    Descriptions are read together, so sharpening the boundary between X and Y
    can blur the one between X and Z. Aggregate gains hide that; this surfaces it
    per tool.
    """
    edited = set(candidate.descriptions)
    baseline_by_id = {o.task_id: o for o in baseline_outcomes}

    per_tool: dict[str, list[tuple[bool, bool]]] = {}
    for t in treated_outcomes:
        if t.gt_tool is None or t.gt_tool in edited:
            continue
        b = baseline_by_id.get(t.task_id)
        if b is None:
            continue
        per_tool.setdefault(t.gt_tool, []).append((b.selection_correct, t.selection_correct))

    out: dict[str, float] = {}
    for tool, pairs in per_tool.items():
        before = sum(1 for b, _ in pairs if b) / len(pairs)
        after = sum(1 for _, a in pairs if a) / len(pairs)
        delta = (after - before) * 100
        if delta < 0:
            out[tool] = delta
    return out


def gate(
    candidate: Candidate,
    current: Mapping[str, str],
    baseline_outcomes: Sequence[TaskOutcome],
    eval_fn: EvalFn,
    min_gain: float = MIN_GAIN_POINTS,
    max_regression: float = MAX_REGRESSION_POINTS,
    enabled: bool = True,
) -> Verdict:
    """Accept or reject one candidate.

    ``enabled=False`` is the E3 ablation: accept every syntactically valid
    rewrite without measuring. It still logs deltas, because the point of the
    ablation is to show what the gate was preventing.
    """
    if not candidate.valid:
        return Verdict(
            candidate,
            accepted=False,
            reason="; ".join(f"{v.kind}: {v.detail}" for v in candidate.violations),
        )

    deltas, treated = evaluate_candidate(candidate, current, baseline_outcomes, eval_fn)
    neighbors = neighbor_regression(candidate, baseline_outcomes, treated)

    if not enabled:
        return Verdict(
            candidate,
            accepted=True,
            reason="gate disabled (ablation): accepted without measurement",
            deltas=deltas,
            neighbor_regressions=neighbors,
        )

    if deltas.selection < min_gain:
        return Verdict(
            candidate,
            accepted=False,
            reason=f"selection gain {deltas.selection:+.1f} below the {min_gain:+.1f} bar",
            deltas=deltas,
            neighbor_regressions=neighbors,
        )

    worst = deltas.worst_regression()
    if worst > max_regression:
        return Verdict(
            candidate,
            accepted=False,
            reason=f"a metric regressed {worst:.1f} points, above the {max_regression:.1f} limit",
            deltas=deltas,
            neighbor_regressions=neighbors,
        )

    if neighbors:
        worst_tool = min(neighbors, key=lambda t: neighbors[t])
        if -neighbors[worst_tool] > max_regression:
            return Verdict(
                candidate,
                accepted=False,
                reason=(
                    f"neighbor regression: {worst_tool} lost {-neighbors[worst_tool]:.1f} points"
                ),
                deltas=deltas,
                neighbor_regressions=neighbors,
            )

    return Verdict(
        candidate,
        accepted=True,
        reason=f"selection {deltas.selection:+.1f} with no metric regressing past the limit",
        deltas=deltas,
        neighbor_regressions=neighbors,
    )


def best_of(verdicts: Sequence[Verdict]) -> Verdict | None:
    """The accepted candidate with the largest selection gain, if any."""
    accepted = [v for v in verdicts if v.accepted and v.deltas is not None]
    if not accepted:
        return next((v for v in verdicts if v.accepted), None)
    return max(accepted, key=lambda v: v.deltas.selection)  # type: ignore[union-attr]
