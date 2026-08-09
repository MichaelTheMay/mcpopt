"""Loop control (plan §5.4).

One round is cluster -> rewrite -> gate. Rounds continue until the loop plateaus
or hits the cap.

The plateau is a result, not a failure: it is where description rewriting stops
buying accuracy on this server, and reporting where that happens is one of the
things the paper is for.

Two ablation switches are config, not forks, so E3 and E4 are one YAML away:
``gate_enabled=False`` accepts every valid rewrite, and ``mode="single"``
rewrites one description at a time instead of disambiguating pairs.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ..llm import CompletionFn
from ..metrics import TaskOutcome, compute
from ..models import ToolSpec
from .accept import EvalFn, Verdict, best_of, gate
from .cluster import Cluster, cluster_failures, successes_for
from .rewrite import (
    BLOCK_TOKEN_CAP,
    CANDIDATES_PER_ROUND,
    DESC_TOKEN_CAP,
    apply_candidate,
    propose,
)

MAX_ROUNDS = 8
PLATEAU_ROUNDS = 3


@dataclass
class OptimizeConfig:
    max_rounds: int = MAX_ROUNDS
    plateau_rounds: int = PLATEAU_ROUNDS
    accept_min_gain: float = 2.0
    max_regression: float = 1.0
    desc_token_cap: int = DESC_TOKEN_CAP
    block_token_cap: int = BLOCK_TOKEN_CAP
    candidates_per_round: int = CANDIDATES_PER_ROUND
    clusters_per_round: int = 3
    #: E3 ablation. False accepts every valid rewrite without measuring.
    gate_enabled: bool = True
    #: E4 ablation. "single" rewrites one description at a time.
    mode: str = "pair"
    rewriter_model: str | None = None


@dataclass
class Round:
    index: int
    verdicts: list[Verdict] = field(default_factory=list)
    accepted: list[Verdict] = field(default_factory=list)
    dev_selection: float = 0.0
    n_clusters: int = 0

    @property
    def made_progress(self) -> bool:
        return bool(self.accepted)


@dataclass
class OptimizeResult:
    descriptions: dict[str, str]
    baseline_descriptions: dict[str, str]
    rounds: list[Round]
    stopped_because: str

    @property
    def curve(self) -> list[float]:
        """opt-dev selection accuracy by round. The x-axis of Figure 2."""
        return [r.dev_selection for r in self.rounds]

    @property
    def all_verdicts(self) -> list[Verdict]:
        """Every candidate ever proposed, accepted or not. The paper's Table 4."""
        return [v for r in self.rounds for v in r.verdicts]

    @property
    def accepted_verdicts(self) -> list[Verdict]:
        return [v for r in self.rounds for v in r.accepted]

    def changed_tools(self) -> list[str]:
        return sorted(
            name
            for name, text in self.descriptions.items()
            if text != self.baseline_descriptions.get(name)
        )

    def log_rows(self) -> list[dict[str, Any]]:
        return [v.as_row() for v in self.all_verdicts]


def optimize(
    specs: Sequence[ToolSpec],
    train_outcomes_fn: EvalFn,
    dev_eval_fn: EvalFn,
    completion: CompletionFn,
    descriptions: Mapping[str, str] | None = None,
    config: OptimizeConfig | None = None,
    train_traces: dict[str, Any] | None = None,
) -> OptimizeResult:
    """Run the optimization loop.

    ``train_outcomes_fn`` runs the agent on opt-train under a description set;
    its failures drive rewriting. ``dev_eval_fn`` runs opt-dev; the gate measures
    there. Keeping them separate is what stops the loop from optimizing against
    the same tasks it is scored on.
    """
    cfg = config or OptimizeConfig()
    baseline = {s.name: s.description for s in specs}
    current = dict(descriptions or baseline)

    rounds: list[Round] = []
    barren = 0
    stopped = f"reached the {cfg.max_rounds}-round cap"

    for i in range(cfg.max_rounds):
        rnd = Round(index=i)

        train_outcomes = list(train_outcomes_fn(current))
        clusters = cluster_failures(train_outcomes, train_traces)
        rnd.n_clusters = len(clusters)
        if not clusters:
            rnd.dev_selection = compute(list(dev_eval_fn(current))).selection_accuracy * 100
            rounds.append(rnd)
            stopped = "no failures left to cluster"
            break

        dev_baseline = list(dev_eval_fn(current))
        rnd.dev_selection = compute(dev_baseline).selection_accuracy * 100

        # Greedy, in severity order: accept one cluster's fix, then re-measure,
        # because edits interact and assuming they compose is how a loop drifts.
        for cluster in clusters[: cfg.clusters_per_round]:
            verdicts = _propose_and_gate(
                cluster, specs, current, dev_baseline, dev_eval_fn, completion, cfg, i
            )
            rnd.verdicts.extend(verdicts)

            winner = best_of(verdicts)
            if winner is not None:
                current = apply_candidate(current, winner.candidate)
                rnd.accepted.append(winner)
                dev_baseline = list(dev_eval_fn(current))

        rounds.append(rnd)

        barren = 0 if rnd.made_progress else barren + 1
        if barren >= cfg.plateau_rounds:
            stopped = f"plateau: {barren} rounds with nothing accepted"
            break

    return OptimizeResult(
        descriptions=current,
        baseline_descriptions=baseline,
        rounds=rounds,
        stopped_because=stopped,
    )


def _propose_and_gate(
    cluster: Cluster,
    specs: Sequence[ToolSpec],
    current: Mapping[str, str],
    dev_baseline: Sequence[TaskOutcome],
    dev_eval_fn: EvalFn,
    completion: CompletionFn,
    cfg: OptimizeConfig,
    round_index: int,
) -> list[Verdict]:
    successes = {tool: successes_for(tool, list(dev_baseline)) for tool in cluster.tools}
    candidates = propose(
        cluster,
        specs,
        current,
        completion,
        successes=successes,
        n=cfg.candidates_per_round,
        mode=cfg.mode,
        round_index=round_index,
        model=cfg.rewriter_model,
        desc_token_cap=cfg.desc_token_cap,
        block_cap=cfg.block_token_cap,
    )
    return [
        gate(
            c,
            current,
            dev_baseline,
            dev_eval_fn,
            min_gain=cfg.accept_min_gain,
            max_regression=cfg.max_regression,
            enabled=cfg.gate_enabled,
        )
        for c in candidates
    ]
