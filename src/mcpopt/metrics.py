"""The four locked metrics and the statistics protocol (plan §4.2, §4.3).

Every number in the paper comes from here. Two rules the definitions encode:

- The four metrics are never collapsed into a composite. Selection accuracy and
  argument accuracy respond to different description edits, and the analysis
  depends on watching them move independently.
- Headline metrics are reported on medium+hard tasks. Easy tasks are tracked
  separately so they cannot inflate a result.

Significance bar: a 95% CI on the paired bootstrap that excludes 0.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

BOOTSTRAP_RESAMPLES = 10_000
CALLS_CAP = 4


# --------------------------------------------------------------------------- #
# Argument normalization (shared with the round-trip gate, plan §3.4)
# --------------------------------------------------------------------------- #


def normalize_value(v: Any) -> Any:
    """Case-fold, trim, coerce ISO dates and int/str so cosmetic diffs are not errors."""
    if isinstance(v, str):
        s = v.strip()
        # An integer written as a string is the same argument.
        try:
            return int(s)
        except ValueError:
            pass
        try:
            return float(s)
        except ValueError:
            pass
        if _looks_like_iso_date(s):
            return s[:10]
        return s.casefold()
    if isinstance(v, bool):
        return v
    if isinstance(v, dict):
        return {k: normalize_value(x) for k, x in sorted(v.items())}
    if isinstance(v, list):
        return [normalize_value(x) for x in v]
    return v


def _looks_like_iso_date(s: str) -> bool:
    return len(s) >= 10 and s[4] == "-" and s[7] == "-" and s[:4].isdigit()


def args_match(expected: dict[str, Any], actual: dict[str, Any]) -> bool:
    """Exact match after normalization. Missing and extra keys both count as mismatches."""
    return normalize_value(expected) == normalize_value(actual)


def args_stated_match(expected: dict[str, Any], actual: dict[str, Any]) -> bool:
    """Every emitted argument must match ground truth; at most one may be omitted.

    The comparison for one-arg-implicit tasks: the NL text deliberately omits a
    single argument, so neither a verifier nor an agent can recover it. The
    subset bound stops an empty emission from passing; the one-key allowance is
    exactly the omitted argument.
    """
    ne, na = normalize_value(expected), normalize_value(actual)
    if any(k not in ne or ne[k] != v for k, v in na.items()):
        return False
    return len(na) >= len(ne) - 1


# --------------------------------------------------------------------------- #
# Per-task outcomes
# --------------------------------------------------------------------------- #


@dataclass
class TaskOutcome:
    """One task's result under one condition. The unit of every paired comparison."""

    task_id: str
    difficulty: str = "med"
    source: str = "sampled"
    register_style: str | None = None
    gt_tool: str | None = None
    first_tool: str | None = None
    emitted_args: dict[str, Any] = field(default_factory=dict)
    gt_args: dict[str, Any] = field(default_factory=dict)
    n_calls: int = 1
    made_any_call: bool = False

    @property
    def selection_correct(self) -> bool:
        return self.first_tool == self.gt_tool

    @property
    def args_correct(self) -> bool:
        """Conditioned on the correct tool: wrong tool means the args cannot be right.

        Implicit-register tasks are judged on the stated subset (the omitted
        argument is unrecoverable by construction); confusion tasks carry no
        ground-truth args and are excluded from the argument metric upstream.
        """
        if not self.selection_correct:
            return False
        if (self.register_style or "").endswith("one_arg_implicit"):
            return args_stated_match(self.gt_args, self.emitted_args)
        return args_match(self.gt_args, self.emitted_args)

    @property
    def scores_arguments(self) -> bool:
        """Whether this task carries argument ground truth worth scoring."""
        return self.source != "confusion" and not self.is_distractor

    @property
    def is_distractor(self) -> bool:
        return self.gt_tool is None


@dataclass
class MetricSet:
    """The four metrics, never collapsed into a composite."""

    selection_accuracy: float
    argument_accuracy: float
    calls_to_completion: float
    unnecessary_call_rate: float
    n: int
    n_distractors: int

    def as_dict(self) -> dict[str, float | int]:
        return {
            "selection_accuracy": self.selection_accuracy,
            "argument_accuracy": self.argument_accuracy,
            "calls_to_completion": self.calls_to_completion,
            "unnecessary_call_rate": self.unnecessary_call_rate,
            "n": self.n,
            "n_distractors": self.n_distractors,
        }


HEADLINE_DIFFICULTIES = ("med", "hard")


def filter_headline(outcomes: Sequence[TaskOutcome]) -> list[TaskOutcome]:
    """Medium and hard only. Easy is tracked separately so it cannot inflate results.

    Distractors always stay: they exist solely to feed the unnecessary-call
    metric, and difficulty binning them out would silently zero that column.
    """
    return [o for o in outcomes if o.is_distractor or o.difficulty in HEADLINE_DIFFICULTIES]


def compute(outcomes: Sequence[TaskOutcome]) -> MetricSet:
    real = [o for o in outcomes if not o.is_distractor]
    distractors = [o for o in outcomes if o.is_distractor]

    selection = _mean([o.selection_correct for o in real])
    arguments = _mean([o.args_correct for o in real if o.scores_arguments])
    calls = _mean([min(o.n_calls, CALLS_CAP) for o in real])
    unnecessary = _mean([o.made_any_call for o in distractors])

    return MetricSet(
        selection_accuracy=selection,
        argument_accuracy=arguments,
        calls_to_completion=calls,
        unnecessary_call_rate=unnecessary,
        n=len(real),
        n_distractors=len(distractors),
    )


def _mean(values: Sequence[Any]) -> float:
    if not values:
        return 0.0
    return float(sum(float(v) for v in values) / len(values))


# --------------------------------------------------------------------------- #
# Paired bootstrap (plan §4.3)
# --------------------------------------------------------------------------- #


@dataclass
class BootstrapResult:
    mean_delta: float
    ci_low: float
    ci_high: float
    n: int
    resamples: int

    @property
    def significant(self) -> bool:
        """The bar: the 95% CI excludes 0."""
        return self.ci_low > 0.0 or self.ci_high < 0.0

    def format(self) -> str:
        star = "*" if self.significant else ""
        return f"{self.mean_delta:+.1f} [{self.ci_low:+.1f}, {self.ci_high:+.1f}]{star}"


def paired_bootstrap(
    baseline: Sequence[TaskOutcome],
    treatment: Sequence[TaskOutcome],
    statistic: Callable[[Sequence[TaskOutcome]], float] | None = None,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = 0,
    scale: float = 100.0,
) -> BootstrapResult:
    """Bootstrap the paired delta over tasks. Reported in points by default.

    Pairing is by position, so both sequences must be the same tasks in the same
    order under two conditions; ``align`` enforces that.
    """
    if len(baseline) != len(treatment):
        raise ValueError("paired bootstrap needs equal-length, aligned sequences")
    if not baseline:
        return BootstrapResult(0.0, 0.0, 0.0, 0, resamples)

    stat = statistic or (lambda os_: compute(os_).selection_accuracy)
    n = len(baseline)
    observed = (stat(treatment) - stat(baseline)) * scale

    rng = random.Random(seed)
    deltas = []
    for _ in range(resamples):
        idx = [rng.randrange(n) for _ in range(n)]
        b = [baseline[i] for i in idx]
        t = [treatment[i] for i in idx]
        deltas.append((stat(t) - stat(b)) * scale)

    deltas.sort()
    lo = deltas[int(0.025 * resamples)]
    hi = deltas[min(int(0.975 * resamples), resamples - 1)]
    return BootstrapResult(observed, lo, hi, n, resamples)


def align(
    baseline: Sequence[TaskOutcome], treatment: Sequence[TaskOutcome]
) -> tuple[list[TaskOutcome], list[TaskOutcome]]:
    """Restrict both conditions to their shared task ids, in a stable order."""
    b_by_id = {o.task_id: o for o in baseline}
    t_by_id = {o.task_id: o for o in treatment}
    shared = [tid for tid in b_by_id if tid in t_by_id]
    shared.sort()
    return [b_by_id[i] for i in shared], [t_by_id[i] for i in shared]


# --------------------------------------------------------------------------- #
# McNemar's test (plan §4.3)
# --------------------------------------------------------------------------- #


@dataclass
class McNemarResult:
    b: int  # baseline correct, treatment wrong
    c: int  # baseline wrong, treatment correct
    p_value: float
    n_discordant: int

    @property
    def significant(self) -> bool:
        return self.p_value < 0.05


def mcnemar(
    baseline: Sequence[TaskOutcome],
    treatment: Sequence[TaskOutcome],
    correct: Callable[[TaskOutcome], bool] | None = None,
) -> McNemarResult:
    """Exact binomial McNemar on paired selection accuracy.

    Exact rather than chi-square: discordant-pair counts here are routinely
    small, which is where the chi-square approximation misbehaves. Computed
    with math.comb so the library needs no scipy.
    """
    if len(baseline) != len(treatment):
        raise ValueError("McNemar needs equal-length, aligned sequences")
    ok = correct or (lambda o: o.selection_correct)

    b = sum(1 for x, y in zip(baseline, treatment, strict=True) if ok(x) and not ok(y))
    c = sum(1 for x, y in zip(baseline, treatment, strict=True) if not ok(x) and ok(y))
    return McNemarResult(b=b, c=c, p_value=_exact_binomial_two_sided(b, c), n_discordant=b + c)


def _exact_binomial_two_sided(b: int, c: int) -> float:
    """Two-sided exact sign test on the discordant pairs, p=0.5 under the null."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


# --------------------------------------------------------------------------- #
# Length pressure (plan §5.5)
# --------------------------------------------------------------------------- #


def tokens_per_point(
    delta_points: float, baseline_tokens: int, optimized_tokens: int
) -> float | None:
    """Added description tokens per point of selection accuracy gained.

    Makes "the descriptions just got longer" an answerable question rather than
    a silent failure mode. None when there was no gain to divide by.
    """
    if delta_points <= 0:
        return None
    return (optimized_tokens - baseline_tokens) / delta_points


def estimate_tokens(text: str) -> int:
    """Cheap, dependency-free token estimate. Consistent across runs, which is what matters."""
    return max(1, round(len(text) / 4)) if text else 0
