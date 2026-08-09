from __future__ import annotations

from mcpopt.confuse import (
    BOUNDARY_TASKS_PER_PAIR,
    ConfusionPair,
    boundary_tasks,
    cosine,
    discriminating_count,
    distractor_tasks,
    hashing_embed,
    mine_pairs,
    schema_summary,
)
from mcpopt.llm import scripted
from mcpopt.models import ParamSpec, ToolSpec, strip_descriptions


def nd(name: str, *params: str) -> object:
    return strip_descriptions(ToolSpec(name=name, params=[ParamSpec(name=p) for p in params]))


# --------------------------------------------------------------------------- #
# Embedding input
# --------------------------------------------------------------------------- #


def test_summary_is_built_from_structure_not_prose(messy_specs) -> None:
    """Embedding descriptions would mine confusion in the optimization target."""
    spec = messy_specs[1].model_copy(deep=True)
    spec.description = "SENTINELTEXT"
    spec.params[0].description = "SENTINELTEXT"
    summary = schema_summary(strip_descriptions(spec))
    assert "SENTINELTEXT" not in summary
    assert "search widgets" in summary and "query" in summary


def test_summary_includes_enums_and_formats(messy_specs) -> None:
    summary = schema_summary(strip_descriptions(messy_specs[1]))
    assert "open" in summary and "date" in summary


# --------------------------------------------------------------------------- #
# Similarity
# --------------------------------------------------------------------------- #


def test_cosine_endpoints() -> None:
    assert cosine([1, 0], [1, 0]) == 1.0
    assert cosine([1, 0], [0, 1]) == 0.0
    assert cosine([0, 0], [1, 1]) == 0.0


def test_hashing_embed_is_stable_across_processes() -> None:
    """Salted hashing would mine different pairs every run and drift the eval set."""
    import subprocess
    import sys

    script = (
        "from mcpopt.confuse import hashing_embed;"
        "print(sum(i * v for i, v in enumerate(hashing_embed(['list widgets'])[0])))"
    )
    runs = {
        subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True, check=True
        ).stdout.strip()
        for _ in range(2)
    }
    assert len(runs) == 1
    local = sum(i * v for i, v in enumerate(hashing_embed(["list widgets"])[0]))
    assert str(local) == runs.pop()


def test_similar_schemas_rank_above_dissimilar_ones() -> None:
    specs = [
        nd("list_issues", "repo", "state"),
        nd("list_pull_requests", "repo", "state"),
        nd("upload_avatar_image", "binary_blob"),
    ]
    pairs = mine_pairs(specs, k=3)
    top = pairs[0]
    assert {top.a, top.b} == {"list_issues", "list_pull_requests"}
    assert top.similarity > pairs[-1].similarity


def test_mining_returns_at_most_k_pairs() -> None:
    specs = [nd(f"tool_{i}", "a", "b") for i in range(6)]
    assert len(mine_pairs(specs, k=3)) == 3


def test_a_single_tool_server_has_no_pairs() -> None:
    assert mine_pairs([nd("only", "a")]) == []


def test_mining_accepts_an_injected_embedding_fn() -> None:
    """Tests must never download a sentence-transformer model."""
    calls = []

    def fake_embed(texts):
        calls.append(texts)
        return [[1.0, 0.0], [0.9, 0.1]]

    pairs = mine_pairs([nd("a", "x"), nd("b", "x")], embed=fake_embed)
    assert len(calls) == 1 and len(pairs) == 1


# --------------------------------------------------------------------------- #
# Boundary tasks
# --------------------------------------------------------------------------- #


BOUNDARY_RESPONSE = "\n".join(
    [
        "1. show me the open issues",
        "2. what issues are still unresolved",
        "3. list the pull requests awaiting review",
        "4. which PRs are open right now",
        "5. what work is outstanding on the repo",
        "6. what changes are waiting to be merged",
    ]
)


def test_boundary_tasks_split_ground_truth_between_both_tools() -> None:
    pair = ConfusionPair("list_issues", "list_prs", 0.9)
    records = boundary_tasks(
        pair, nd("list_issues", "repo"), nd("list_prs", "repo"), scripted([BOUNDARY_RESPONSE])
    )
    assert len(records) == BOUNDARY_TASKS_PER_PAIR
    assert sum(1 for r in records if r.gt_tool == "list_issues") == 3
    assert sum(1 for r in records if r.gt_tool == "list_prs") == 3


def test_boundary_tasks_are_hard_by_construction() -> None:
    records = boundary_tasks(
        ConfusionPair("a", "b", 0.9), nd("a", "x"), nd("b", "x"), scripted([BOUNDARY_RESPONSE])
    )
    assert all(r.difficulty == "hard" for r in records)
    assert all(r.source == "confusion" for r in records)


def test_numbering_and_bullets_are_stripped_from_generations() -> None:
    records = boundary_tasks(
        ConfusionPair("a", "b", 0.9),
        nd("a", "x"),
        nd("b", "x"),
        scripted(["- 1) first request\n* 2. second request"]),
    )
    assert records[0].nl_task == "first request"
    assert records[1].nl_task == "second request"


def test_a_pair_that_produced_nothing_is_detectable() -> None:
    """Zero discriminating tasks is what fires R7: a human authors two."""
    pair = ConfusionPair("a", "b", 0.9)
    empty = boundary_tasks(pair, nd("a", "x"), nd("b", "x"), scripted([""]))
    assert discriminating_count(empty, pair) == 0

    full = boundary_tasks(pair, nd("a", "x"), nd("b", "x"), scripted([BOUNDARY_RESPONSE]))
    assert discriminating_count(full, pair) == BOUNDARY_TASKS_PER_PAIR


# --------------------------------------------------------------------------- #
# Distractors
# --------------------------------------------------------------------------- #


def test_distractors_have_no_ground_truth_tool() -> None:
    """Without these, always-call and knows-when-to-stop score identically."""
    response = "\n".join(f"{i}. impossible request {i}" for i in range(1, 6))
    records = distractor_tasks([nd("a", "x")], scripted([response]), n=5)
    assert len(records) == 5
    assert all(r.gt_tool is None and r.source == "distractor" for r in records)


def test_distractor_count_is_capped_at_n() -> None:
    response = "\n".join(f"{i}. request {i}" for i in range(1, 21))
    assert len(distractor_tasks([nd("a", "x")], scripted([response]), n=3)) == 3
