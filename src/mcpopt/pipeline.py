"""End-to-end eval synthesis: schemas in, labeled tasks out (plan §3).

Wires the synthesis lane together in the one order the design allows: sample,
ground, back-translate, mine confusions, add distractors, gate, route. Nothing
here is clever; the value is that the firewall and the tier bookkeeping hold
across module boundaries, which is easy to get wrong when a caller assembles
these by hand.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from . import backtranslate as bt
from . import confuse, gates, prompts
from .config import Config
from .ground import ValuePool, ground_args
from .llm import CompletionFn
from .models import TaskRecord, ToolSpec, strip_descriptions
from .sampler import sample_args


@dataclass
class SynthesisResult:
    tasks: list[TaskRecord]
    routings: list[gates.Routing] = field(default_factory=list)
    entropy_bits: float = gates.ENTROPY_FLAG_BITS

    @property
    def flag_rate(self) -> float:
        return gates.review_fraction(self.routings)

    def stats(self) -> dict[str, Any]:
        return {
            "total": len(self.tasks),
            "easy": sum(1 for t in self.tasks if t.difficulty == "easy"),
            "med": sum(1 for t in self.tasks if t.difficulty == "med"),
            "hard": sum(1 for t in self.tasks if t.difficulty == "hard"),
            "distractors": sum(1 for t in self.tasks if t.source == "distractor"),
            "confusion": sum(1 for t in self.tasks if t.source == "confusion"),
            "tier_c": sum(1 for t in self.tasks if t.arg_tier == "C"),
            "flag_rate": self.flag_rate,
            "entropy_bits": self.entropy_bits,
        }


def synthesize(
    specs: Sequence[ToolSpec],
    completion: CompletionFn,
    cfg: Config | None = None,
    pool_a: ValuePool | None = None,
    pool_b: ValuePool | None = None,
    embed: Any = None,
    n_calls: int = 20,
) -> SynthesisResult:
    """Build a labeled eval set for one server.

    ``completion`` is used for every LLM role; ``cfg.models`` selects which model
    each call goes to. Passing a scripted completion makes the whole pipeline
    run offline.
    """
    cfg = cfg or Config()
    rng = random.Random(cfg.eval.seed)
    pool_a = pool_a or ValuePool()

    stripped = [strip_descriptions(s) for s in specs]
    by_name = {s.name: s for s in specs}
    stripped_by_name = {s.name: s for s in stripped}
    prov = prompts.provenance("backtranslate.v1", "roundtrip.v1")

    # 1. Sample and ground ground-truth calls.
    calls: list[tuple[Any, dict[str, Any]]] = []
    tiers: list[dict[str, str]] = []
    for spec in specs:
        for _ in range(n_calls):
            sampled = sample_args(spec, rng)
            grounded = ground_args(
                spec, sampled, pool_a, pool_b, completion, rng, model=cfg.models.backtranslate
            )
            calls.append((stripped_by_name[spec.name], grounded.args))
            tiers.append(grounded.tiers)

    # 2. Back-translate into natural-language tasks.
    tasks = bt.backtranslate(
        calls,
        completion,
        rng,
        model=cfg.models.backtranslate,
        arg_tiers=tiers,
        prompt_provenance=prov,
    )

    # 3. Boundary tasks from confusion pairs.
    for pair in confuse.mine_pairs(stripped, embed=embed):
        a, b = stripped_by_name.get(pair.a), stripped_by_name.get(pair.b)
        if a is None or b is None:
            continue
        tasks.extend(
            confuse.boundary_tasks(
                pair, a, b, completion, model=cfg.models.backtranslate, prompt_provenance=prov
            )
        )

    # 4. Distractors, so over-eager calling is visible.
    tasks.extend(
        confuse.distractor_tasks(
            stripped,
            completion,
            n=cfg.eval.distractors,
            model=cfg.models.backtranslate,
            prompt_provenance=prov,
        )
    )

    # 5. Gate every item, then route it.
    for task in tasks:
        gates.apply_gates(
            task,
            by_name.get(task.gt_tool or ""),
            stripped,
            completion,
            model=cfg.models.roundtrip,
            k=cfg.eval.roundtrip_k,
        )

    routings, bits = gates.fit_review_budget(
        tasks, specs, budget=cfg.eval.review_budget, start_bits=cfg.eval.entropy_flag_bits
    )
    return SynthesisResult(tasks=tasks, routings=routings, entropy_bits=bits)
