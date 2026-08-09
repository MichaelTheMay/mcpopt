from __future__ import annotations

import random

from mcpopt.backtranslate import (
    ARG_COMPLETENESS,
    REGISTERS,
    MatrixCell,
    backtranslate,
    backtranslate_one,
    build_prompt,
    generation_matrix,
    matrix_coverage,
    pick_implicit_arg,
)
from mcpopt.llm import scripted
from mcpopt.models import strip_descriptions


def test_matrix_has_one_cell_per_register_and_completeness_pair() -> None:
    cells = generation_matrix()
    assert len(cells) == len(REGISTERS) * len(ARG_COMPLETENESS) == 8
    assert len({c.label for c in cells}) == 8


def test_implicit_arg_only_chosen_for_the_incomplete_half() -> None:
    args = {"query": "x", "status": "open"}
    rng = random.Random(0)
    assert pick_implicit_arg(args, MatrixCell("terse", "all_args_stated"), rng) is None
    assert pick_implicit_arg(args, MatrixCell("terse", "one_arg_implicit"), rng) in args


def test_implicit_arg_is_none_when_there_are_no_args() -> None:
    assert pick_implicit_arg({}, MatrixCell("terse", "one_arg_implicit"), random.Random(0)) is None


def test_prompt_carries_the_register_and_the_implicit_arg(messy_specs) -> None:
    nd = strip_descriptions(messy_specs[1])
    prompt = build_prompt(nd, {"query": "x"}, MatrixCell("typo", "one_arg_implicit"), "query")
    assert "typo" in prompt
    assert "query" in prompt


def test_prompt_cannot_carry_description_text(messy_specs) -> None:
    """The firewall by construction: build_prompt takes ToolSpecNoDesc."""
    spec = messy_specs[1].model_copy(deep=True)
    spec.description = "SENTINELTEXT"
    spec.params[0].description = "SENTINELTEXT"
    prompt = build_prompt(
        strip_descriptions(spec), {"query": "x"}, MatrixCell("terse", "all_args_stated"), None
    )
    assert "SENTINELTEXT" not in prompt


def test_backtranslate_one_returns_text_and_the_implicit_arg(messy_specs) -> None:
    nd = strip_descriptions(messy_specs[1])
    fn = scripted(["  find the open widgets  "])
    text, implicit = backtranslate_one(
        nd, {"query": "open"}, MatrixCell("terse", "one_arg_implicit"), fn, random.Random(1)
    )
    assert text == "find the open widgets"
    assert implicit == "query"


def test_labels_come_from_the_call_not_from_inference(messy_specs) -> None:
    """Ground-truth-first: the label is the call the task was generated from."""
    nd = strip_descriptions(messy_specs[1])
    args = {"query": "open widgets"}
    records = backtranslate([(nd, args)], scripted(["show me open widgets"]), random.Random(1))
    assert records[0].gt_tool == "search_widgets"
    assert records[0].gt_args == args


def test_tasks_spread_across_the_matrix(messy_specs) -> None:
    nd = strip_descriptions(messy_specs[1])
    calls = [(nd, {"query": f"q{i}"}) for i in range(16)]
    records = backtranslate(calls, scripted([f"task {i}" for i in range(16)]), random.Random(1))
    coverage = matrix_coverage(records)
    assert len(records) == 16
    assert set(coverage.values()) == {2}, f"uneven matrix coverage: {coverage}"


def test_empty_generations_are_dropped_not_stored(messy_specs) -> None:
    nd = strip_descriptions(messy_specs[1])
    records = backtranslate([(nd, {"query": "x"})], scripted([""]), random.Random(1))
    assert records == []


def test_task_tier_is_inherited_from_the_worst_argument(messy_specs) -> None:
    nd = strip_descriptions(messy_specs[1])
    records = backtranslate(
        [(nd, {"query": "x", "status": "open"})],
        scripted(["find things"]),
        random.Random(1),
        arg_tiers=[{"query": "A", "status": "C"}],
    )
    assert records[0].arg_tier == "C"


def test_provenance_records_model_and_prompt_hashes(messy_specs) -> None:
    nd = strip_descriptions(messy_specs[1])
    records = backtranslate(
        [(nd, {"query": "x"})],
        scripted(["find things"]),
        random.Random(1),
        model="xai/grok-4",
        prompt_provenance={"backtranslate.v1": "deadbeef"},
    )
    assert records[0].provenance.models["backtranslate"] == "xai/grok-4"
    assert records[0].provenance.prompts["backtranslate.v1"] == "deadbeef"


def test_ids_are_unique_across_a_batch(messy_specs) -> None:
    nd = strip_descriptions(messy_specs[1])
    calls = [(nd, {"query": "same"}) for _ in range(8)]
    records = backtranslate(calls, scripted([f"t{i}" for i in range(8)]), random.Random(1))
    assert len({r.id for r in records}) == 8
