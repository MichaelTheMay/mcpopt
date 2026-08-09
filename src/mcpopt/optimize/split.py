"""Data splits (plan §5.1.1).

Three partitions with strictly different jobs:

- **opt-train** — the agent runs here; its failures drive rewriting.
- **opt-dev** — the acceptance gate measures here. These numbers never appear in
  the paper.
- **holdout** — hand-written tasks, untouched until the final report.

Stratified by difficulty and source so a split cannot accidentally concentrate
the hard or the confusion items on one side and make a comparison meaningless.
"""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Sequence

from ..models import TaskRecord

OPT_TRAIN_FRACTION = 0.7


class HoldoutLeak(RuntimeError):
    """A holdout task reached an optimization split. Every reported number is now suspect."""


def stratum(task: TaskRecord) -> tuple[str, str]:
    return (task.difficulty, task.source)


def split_synthetic(
    tasks: Sequence[TaskRecord],
    train_fraction: float = OPT_TRAIN_FRACTION,
    seed: int = 0,
) -> tuple[list[TaskRecord], list[TaskRecord]]:
    """70/30 opt-train / opt-dev, stratified by (difficulty, source).

    Holdout tasks are rejected rather than filtered: a holdout item arriving here
    means a caller mixed the sets, and silently dropping it would hide that.
    """
    leaked = [t.id for t in tasks if t.source == "holdout"]
    if leaked:
        raise HoldoutLeak(
            f"{len(leaked)} holdout task(s) reached the optimization split: {leaked[:3]}"
        )

    buckets: dict[tuple[str, str], list[TaskRecord]] = defaultdict(list)
    for t in tasks:
        buckets[stratum(t)].append(t)

    rng = random.Random(seed)
    train: list[TaskRecord] = []
    dev: list[TaskRecord] = []
    for key in sorted(buckets):
        items = sorted(buckets[key], key=lambda t: t.id)
        rng.shuffle(items)
        cut = round(len(items) * train_fraction)
        # Never let a stratum contribute to only one side when it has 2+ items.
        if len(items) >= 2:
            cut = min(max(cut, 1), len(items) - 1)
        train.extend(items[:cut])
        dev.extend(items[cut:])
    return train, dev


def stratum_balance(
    train: Sequence[TaskRecord], dev: Sequence[TaskRecord]
) -> dict[tuple[str, str], tuple[int, int]]:
    """Per-stratum (train, dev) counts. For asserting the split did its job."""
    keys = {stratum(t) for t in list(train) + list(dev)}
    return {
        k: (
            sum(1 for t in train if stratum(t) == k),
            sum(1 for t in dev if stratum(t) == k),
        )
        for k in sorted(keys)
    }
