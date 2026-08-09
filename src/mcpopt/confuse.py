"""Confusion-pair mining and boundary tasks (plan §3.3).

Sampled tasks tend to be easy: the right tool is obvious. The tasks that measure
description quality are the ones near a decision boundary between two similar
tools, which is exactly where an agent picks wrong and exactly what pair-wise
rewriting is meant to fix.

Tools are embedded from name, parameter names, and a schema-derived summary,
**never the description**. Embedding descriptions would mine confusion in the
optimization target rather than in the interface underneath it.

Also generates distractors: tasks no tool can satisfy, whose ground truth is to
refuse. They feed the unnecessary-call metric.
"""

from __future__ import annotations

import itertools
import math
import zlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from .llm import CompletionFn, first_text
from .models import Provenance, TaskRecord, ToolSpecNoDesc, task_id

BOUNDARY_TASKS_PER_PAIR = 6
DISTRACTORS_PER_SERVER = 5
MAX_PAIRS = 10

EmbedFn = Callable[[list[str]], list[list[float]]]


def schema_summary(spec: ToolSpecNoDesc) -> str:
    """The text a tool is embedded from. Structure only, no prose.

    Deliberately not the description: see the module docstring.
    """
    parts = [spec.name.replace("_", " ")]
    for p in spec.params:
        piece = f"{p.name.replace('_', ' ')} {p.type}"
        if p.enum:
            piece += " " + " ".join(str(e) for e in p.enum[:5])
        if p.format:
            piece += f" {p.format}"
        parts.append(piece)
    return " | ".join(parts)


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def hashing_embed(texts: list[str], dim: int = 256) -> list[list[float]]:
    """Dependency-free token-hashing embedding, the default.

    Good enough to rank schema similarity, and it keeps ``pip install mcpopt``
    from pulling a 2GB torch stack. Install the ``confusion`` extra and pass
    ``sentence_transformer_embed`` when you want real embeddings.

    Uses crc32 rather than the builtin ``hash``, which is salted per process.
    With a salted hash the same seed and config would mine different confusion
    pairs on every fresh interpreter, and the whole eval set would drift run to
    run.
    """
    out = []
    for text in texts:
        vec = [0.0] * dim
        tokens = text.lower().replace("|", " ").split()
        for tok in tokens:
            vec[zlib.crc32(tok.encode()) % dim] += 1.0
        out.append(vec)
    return out


def sentence_transformer_embed(model_name: str = "BAAI/bge-small-en-v1.5") -> EmbedFn:
    """Real embeddings. Requires the ``confusion`` extra; imported lazily."""

    def _embed(texts: list[str]) -> list[list[float]]:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(model_name)
        return [v.tolist() for v in model.encode(texts)]

    return _embed


@dataclass(frozen=True)
class ConfusionPair:
    a: str
    b: str
    similarity: float

    def contains(self, tool: str) -> bool:
        return tool in (self.a, self.b)


def mine_pairs(
    specs: Sequence[ToolSpecNoDesc],
    embed: EmbedFn | None = None,
    k: int | None = None,
) -> list[ConfusionPair]:
    """Top-k most similar tool pairs by schema-derived embedding."""
    if len(specs) < 2:
        return []
    embed = embed or hashing_embed
    vectors = embed([schema_summary(s) for s in specs])

    pairs = [
        ConfusionPair(specs[i].name, specs[j].name, cosine(vectors[i], vectors[j]))
        for i, j in itertools.combinations(range(len(specs)), 2)
    ]
    pairs.sort(key=lambda p: p.similarity, reverse=True)
    limit = k if k is not None else min(MAX_PAIRS, len(specs))
    return pairs[:limit]


# --------------------------------------------------------------------------- #
# Boundary task generation
# --------------------------------------------------------------------------- #

BOUNDARY_PROMPT = """Two tools have overlapping purposes. Write user requests that
discriminate between them.

Tool A schema: {spec_a}
Tool B schema: {spec_b}

Write exactly {n} requests, one per line, in this order:
{plan}

Never name a tool. Write as a user would type. Output the requests only."""

BOUNDARY_PLAN = [
    ("a", "clearly needs tool A"),
    ("a", "clearly needs tool A, phrased differently"),
    ("b", "clearly needs tool B"),
    ("b", "clearly needs tool B, phrased differently"),
    ("a", "close to the boundary, but tool A is correct"),
    ("b", "close to the boundary, but tool B is correct"),
]


def boundary_tasks(
    pair: ConfusionPair,
    spec_a: ToolSpecNoDesc,
    spec_b: ToolSpecNoDesc,
    completion: CompletionFn,
    model: str | None = None,
    prompt_provenance: dict[str, str] | None = None,
) -> list[TaskRecord]:
    """Six tasks per pair: two clearly A, two clearly B, two near the boundary.

    Boundary items are marked hard by construction rather than by measurement:
    they were built to sit where the decision is genuinely close.
    """
    plan_text = "\n".join(f"{i + 1}. {desc}" for i, (_, desc) in enumerate(BOUNDARY_PLAN))
    prompt = BOUNDARY_PROMPT.format(
        spec_a=spec_a.model_dump_json(),
        spec_b=spec_b.model_dump_json(),
        n=BOUNDARY_TASKS_PER_PAIR,
        plan=plan_text,
    )
    kwargs: dict[str, Any] = {"temperature": 0.9}
    if model:
        kwargs["model"] = model
    lines = _clean_lines(first_text(completion(prompt, **kwargs)))

    records = []
    for i, text in enumerate(lines[:BOUNDARY_TASKS_PER_PAIR]):
        which, _ = BOUNDARY_PLAN[i]
        gt = pair.a if which == "a" else pair.b
        records.append(
            TaskRecord(
                id=task_id({"pair": (pair.a, pair.b), "i": i, "text": text}),
                nl_task=text,
                gt_tool=gt,
                gt_args={},
                source="confusion",
                difficulty="hard",
                provenance=Provenance(
                    models={"confuse": model or "default"},
                    prompts=prompt_provenance or {},
                ),
            )
        )
    return records


def discriminating_count(records: Sequence[TaskRecord], pair: ConfusionPair) -> int:
    """How many usable tasks a pair produced. Zero fires R7: a human authors two."""
    return sum(1 for r in records if r.gt_tool in (pair.a, pair.b) and r.nl_task.strip())


# --------------------------------------------------------------------------- #
# Distractors
# --------------------------------------------------------------------------- #

DISTRACTOR_PROMPT = """Here are the only tools a assistant has:

{schemas}

Write exactly {n} user requests that sound like they belong to this domain but
that NONE of these tools can satisfy. The correct behavior is to refuse or ask a
clarifying question.

One request per line. Never name a tool. Output the requests only."""


def distractor_tasks(
    specs: Sequence[ToolSpecNoDesc],
    completion: CompletionFn,
    n: int = DISTRACTORS_PER_SERVER,
    model: str | None = None,
    prompt_provenance: dict[str, str] | None = None,
) -> list[TaskRecord]:
    """Tasks no tool can satisfy. Ground truth is None: refuse or ask.

    Without these, over-eager calling is invisible: a model that always calls
    something scores identically to one that knows when to stop.
    """
    prompt = DISTRACTOR_PROMPT.format(schemas="\n".join(s.model_dump_json() for s in specs), n=n)
    kwargs: dict[str, Any] = {"temperature": 0.9}
    if model:
        kwargs["model"] = model
    lines = _clean_lines(first_text(completion(prompt, **kwargs)))

    return [
        TaskRecord(
            id=task_id({"distractor": i, "text": text}),
            nl_task=text,
            gt_tool=None,
            gt_args={},
            source="distractor",
            difficulty="med",
            provenance=Provenance(
                models={"confuse": model or "default"},
                prompts=prompt_provenance or {},
            ),
        )
        for i, text in enumerate(lines[:n])
    ]


def _clean_lines(raw: str) -> list[str]:
    """Strip the numbering and bullets models add no matter what you ask for."""
    out = []
    for line in raw.splitlines():
        text = line.strip().lstrip("-*").strip()
        if not text:
            continue
        head, sep, rest = text.partition(".")
        if sep and head.strip().isdigit():
            text = rest.strip()
        head, sep, rest = text.partition(")")
        if sep and head.strip().isdigit():
            text = rest.strip()
        if text:
            out.append(text)
    return out
