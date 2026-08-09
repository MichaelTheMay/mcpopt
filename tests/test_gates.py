"""Quality gates and R1-R7 routing. Every rule gets a test that fires it."""

from __future__ import annotations

import json
import math

import pytest

from mcpopt.classify import classify
from mcpopt.gates import (
    AUTO_ACCEPT,
    HUMAN_REVIEW,
    REGENERATE,
    ROUTING_TABLE,
    apply_gates,
    bin_difficulty,
    fit_review_budget,
    is_well_formed,
    review_fraction,
    roundtrip,
    route,
    route_all,
    schema_ok,
    tool_entropy,
)
from mcpopt.llm import scripted
from mcpopt.models import Classification, GateResults, TaskRecord, ToolSpec, strip_descriptions


def task(**kw) -> TaskRecord:
    base = dict(
        id="t1",
        nl_task="show me the widgets that are still open",
        gt_tool="search_widgets",
        gt_args={"query": "open widgets"},
        arg_tier="A",
    )
    base.update(kw)
    return TaskRecord(**base)


def call(tool: str | None, args: dict | None = None) -> str:
    return json.dumps({"tool": tool, "args": args or {}})


# --------------------------------------------------------------------------- #
# Entropy
# --------------------------------------------------------------------------- #


def test_unanimous_recovery_has_zero_entropy() -> None:
    assert tool_entropy(["a"] * 5) == 0.0


def test_two_way_split_is_one_bit() -> None:
    assert tool_entropy(["a", "a", "b", "b"]) == pytest.approx(1.0)


def test_four_way_split_is_two_bits() -> None:
    assert tool_entropy(["a", "b", "c", "d"]) == pytest.approx(2.0)


def test_lopsided_split_matches_shannon_by_hand() -> None:
    """4/5 and 1/5: -(0.8*log2 0.8 + 0.2*log2 0.2)."""
    expected = -(0.8 * math.log2(0.8) + 0.2 * math.log2(0.2))
    assert tool_entropy(["a"] * 4 + ["b"]) == pytest.approx(expected)


def test_empty_choices_is_zero_not_an_error() -> None:
    assert tool_entropy([]) == 0.0


# --------------------------------------------------------------------------- #
# Round-trip
# --------------------------------------------------------------------------- #


def test_roundtrip_passes_when_the_majority_recovers_tool_and_args(messy_specs) -> None:
    nd = [strip_descriptions(s) for s in messy_specs]
    fn = scripted([[call("search_widgets", {"query": "open widgets"})] * 5])
    r = roundtrip(task(), nd, fn, k=5)
    assert r.tool_passes == 5 and r.passed and r.entropy_bits == 0.0


def test_roundtrip_fails_when_the_majority_picks_another_tool(messy_specs) -> None:
    nd = [strip_descriptions(s) for s in messy_specs]
    responses = [call("list_widgets")] * 4 + [call("search_widgets", {"query": "open widgets"})]
    r = roundtrip(task(), nd, scripted([responses]), k=5)
    assert r.tool_passes == 1 and not r.passed


def test_roundtrip_fails_when_tool_is_right_but_no_sample_has_right_args(messy_specs) -> None:
    """Recovering the tool with the wrong arguments is not a round-trip pass."""
    nd = [strip_descriptions(s) for s in messy_specs]
    responses = [call("search_widgets", {"query": "something else"})] * 5
    r = roundtrip(task(), nd, scripted([responses]), k=5)
    assert r.tool_passes == 5 and r.args_passes == 0 and not r.passed


def test_roundtrip_pass_means_majority_at_the_k_actually_used(messy_specs) -> None:
    """With k=3, two of three is a pass. Comparing to the default k would demand 3/3."""
    nd = [strip_descriptions(s) for s in messy_specs]
    good = call("search_widgets", {"query": "open widgets"})
    r = roundtrip(task(), nd, scripted([[good, good, call("list_widgets")]]), k=3)
    assert r.tool_passes == 2 and r.passed


def test_roundtrip_survives_unparseable_responses(messy_specs) -> None:
    nd = [strip_descriptions(s) for s in messy_specs]
    responses = ["I cannot help with that"] * 5
    r = roundtrip(task(), nd, scripted([responses]), k=5)
    assert r.recovered_tools == [None] * 5 and not r.passed


def test_roundtrip_prompt_never_contains_description_text(messy_specs) -> None:
    """The gate reads schemas only. A gate that sees the target is not a verifier."""
    specs = [s.model_copy(deep=True) for s in messy_specs]
    for s in specs:
        s.description = "SENTINELTEXT"
    nd = [strip_descriptions(s) for s in specs]
    fn = scripted([[call("search_widgets")] * 5])
    roundtrip(task(), nd, fn, k=5)
    assert "SENTINELTEXT" not in fn.calls[0]["prompt"]


# --------------------------------------------------------------------------- #
# Difficulty binning
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("pass_at_5", "expected"),
    [(5, "easy"), (4, "med"), (3, "med"), (2, "hard"), (0, "hard")],
)
def test_difficulty_bins_match_the_spec(pass_at_5: int, expected: str) -> None:
    assert bin_difficulty(pass_at_5) == expected


def test_difficulty_bins_scale_with_k() -> None:
    """A cheaper k=3 gate must still sort, not call everything hard."""
    assert bin_difficulty(3, k=3) == "easy"
    assert bin_difficulty(2, k=3) == "med"
    assert bin_difficulty(1, k=3) == "hard"


# --------------------------------------------------------------------------- #
# Schema validation
# --------------------------------------------------------------------------- #


def test_schema_gate_rejects_args_the_server_would_reject(messy_specs) -> None:
    search = next(s for s in messy_specs if s.name == "search_widgets")
    assert schema_ok(task(gt_args={"query": "x", "status": "open"}), search)
    assert not schema_ok(task(gt_args={"query": "x", "status": "nonexistent"}), search)


def test_schema_gate_requires_required_params(messy_specs) -> None:
    search = next(s for s in messy_specs if s.name == "search_widgets")
    assert not schema_ok(task(gt_args={"status": "open"}), search)


def test_distractors_have_nothing_to_validate() -> None:
    assert schema_ok(task(gt_tool=None, gt_args={}), None)


# --------------------------------------------------------------------------- #
# Well-formedness
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "text",
    ["show me the open widgets", "list every widget created since last tuesday please"],
)
def test_real_requests_are_well_formed(text: str) -> None:
    assert is_well_formed(text)


@pytest.mark.parametrize(
    "text",
    [
        "hi",  # too short
        "word " * 200,  # too long
        "12345 67890",  # no letters
        "Schema: {type: object} Register: terse",  # echoed its own instructions
    ],
)
def test_generation_artifacts_are_not_well_formed(text: str) -> None:
    assert not is_well_formed(text)


# --------------------------------------------------------------------------- #
# Routing: one test per rule
# --------------------------------------------------------------------------- #


def read_spec(name="search_widgets") -> ToolSpec:
    return ToolSpec(name=name, classification=Classification.READ)


def test_r1_auto_accepts_the_clean_case() -> None:
    t = task(gates=GateResults(roundtrip=True, entropy=0.1, schema_ok=True))
    r = route(t, read_spec())
    assert (r.rule, r.destination) == ("R1", AUTO_ACCEPT)


def test_r2_sends_a_wellformed_roundtrip_failure_to_review() -> None:
    t = task(gates=GateResults(roundtrip=False, entropy=0.1, schema_ok=True))
    r = route(t, read_spec())
    assert (r.rule, r.destination) == ("R2", HUMAN_REVIEW)


def test_r3_flags_genuine_ambiguity() -> None:
    t = task(gates=GateResults(roundtrip=True, entropy=1.5, schema_ok=True))
    r = route(t, read_spec())
    assert (r.rule, r.destination) == ("R3", HUMAN_REVIEW)


def test_r4_flags_every_synthetic_argument() -> None:
    t = task(arg_tier="C", gates=GateResults(roundtrip=True, entropy=0.1, schema_ok=True))
    r = route(t, read_spec())
    assert (r.rule, r.destination) == ("R4", HUMAN_REVIEW)


def test_r5_flags_write_and_destructive_ground_truth() -> None:
    t = task(
        gt_tool="create_widget", gates=GateResults(roundtrip=True, entropy=0.1, schema_ok=True)
    )
    for cls in (Classification.WRITE, Classification.DESTRUCTIVE):
        r = route(t, ToolSpec(name="create_widget", classification=cls))
        assert (r.rule, r.destination) == ("R5", HUMAN_REVIEW)


def test_r6_regenerates_a_malformed_roundtrip_failure() -> None:
    t = task(nl_task="hi", gates=GateResults(roundtrip=False, entropy=0.1, schema_ok=True))
    r = route(t, read_spec())
    assert (r.rule, r.destination) == ("R6", REGENERATE)


def test_schema_failure_regenerates_regardless_of_everything_else() -> None:
    t = task(gates=GateResults(roundtrip=True, entropy=0.0, schema_ok=False))
    r = route(t, read_spec())
    assert r.destination == REGENERATE


def test_safety_rules_outrank_auto_accept() -> None:
    """A Tier-C argument or a write tool must never auto-accept on a clean round-trip."""
    clean = GateResults(roundtrip=True, entropy=0.0, schema_ok=True)
    assert route(task(arg_tier="C", gates=clean), read_spec()).destination == HUMAN_REVIEW
    write = ToolSpec(name="search_widgets", classification=Classification.WRITE)
    assert route(task(gates=clean), write).destination == HUMAN_REVIEW


def test_routing_table_covers_r1_through_r7() -> None:
    assert [r.id for r in ROUTING_TABLE] == [f"R{i}" for i in range(1, 8)]


def test_route_all_records_the_rule_and_sets_review_state() -> None:
    tasks = [
        task(id="a", gates=GateResults(roundtrip=True, entropy=0.1, schema_ok=True)),
        task(id="b", gates=GateResults(roundtrip=False, entropy=0.1, schema_ok=True)),
    ]
    route_all(tasks, [read_spec()])
    assert tasks[0].provenance.routing_rule == "R1" and tasks[0].review == "auto"
    assert tasks[1].provenance.routing_rule == "R2" and tasks[1].review == "pending"


# --------------------------------------------------------------------------- #
# Review budget
# --------------------------------------------------------------------------- #


def test_review_fraction_counts_only_human_destinations() -> None:
    tasks = [task(id="a", gates=GateResults(roundtrip=True, entropy=0.1, schema_ok=True))] + [
        task(id=str(i), gates=GateResults(roundtrip=True, entropy=1.5, schema_ok=True))
        for i in range(3)
    ]
    assert review_fraction(route_all(tasks, [read_spec()])) == 0.75


def test_loosening_entropy_brings_the_flagged_fraction_under_budget() -> None:
    tasks = [
        task(id=str(i), gates=GateResults(roundtrip=True, entropy=0.9, schema_ok=True))
        for i in range(10)
    ]
    before = review_fraction(route_all(tasks, [read_spec()]))
    routings, bits = fit_review_budget(tasks, [read_spec()], budget=0.2)
    assert before == 1.0
    assert review_fraction(routings) <= 0.2 and bits > 0.7


def test_the_budget_never_trades_away_a_safety_rule() -> None:
    """Tier-C items stay flagged no matter how tight the budget gets."""
    tasks = [
        task(
            id=str(i), arg_tier="C", gates=GateResults(roundtrip=True, entropy=0.0, schema_ok=True)
        )
        for i in range(10)
    ]
    routings, _ = fit_review_budget(tasks, [read_spec()], budget=0.0)
    assert review_fraction(routings) == 1.0
    assert all(r.rule == "R4" for r in routings)


# --------------------------------------------------------------------------- #
# End to end over one item
# --------------------------------------------------------------------------- #


def test_apply_gates_writes_every_gate_result_and_the_difficulty(messy_specs) -> None:
    classify(messy_specs)
    search = next(s for s in messy_specs if s.name == "search_widgets")
    nd = [strip_descriptions(s) for s in messy_specs]
    t = task(gt_args={"query": "open widgets"})
    fn = scripted([[call("search_widgets", {"query": "open widgets"})] * 5])

    apply_gates(t, search, nd, fn, k=5)
    assert t.gates.roundtrip is True
    assert t.gates.entropy == 0.0
    assert t.gates.schema_ok is True
    assert t.difficulty == "easy"
    assert route(t, search).rule == "R1"


# --------------------------------------------------------------------------- #
# Argument-match modes (selection-only confusion tasks, implicit-arg cells)
# --------------------------------------------------------------------------- #


def test_confusion_tasks_pass_roundtrip_on_tool_recovery_alone(messy_specs) -> None:
    """Boundary tasks carry empty gt_args by design; args must not gate them."""
    nd = [strip_descriptions(s) for s in messy_specs]
    t = task(source="confusion", gt_args={}, difficulty="hard")
    fn = scripted([[call("search_widgets", {"query": "anything at all"})] * 5])
    r = roundtrip(t, nd, fn, k=5)
    assert r.passed


def test_confusion_tasks_keep_constructed_hard_difficulty(messy_specs) -> None:
    nd = [strip_descriptions(s) for s in messy_specs]
    t = task(source="confusion", gt_args={}, difficulty="hard")
    fn = scripted([[call("search_widgets", {})] * 5])
    apply_gates(t, messy_specs[0], nd, fn, k=5)
    assert t.difficulty == "hard"


def test_confusion_tasks_skip_schema_validation() -> None:
    t = task(source="confusion", gt_args={})
    spec = ToolSpec(
        name="search_widgets",
        description="",
        classification=Classification.READ,
        raw_schema={"type": "object", "required": ["query"]},
    )
    assert schema_ok(t, spec)


def test_implicit_cell_passes_when_verifier_omits_the_implicit_arg(messy_specs) -> None:
    """one_arg_implicit deliberately omits an argument the verifier cannot recover."""
    nd = [strip_descriptions(s) for s in messy_specs]
    t = task(
        register_style="terse/one_arg_implicit",
        gt_args={"query": "open widgets", "limit": 10},
    )
    fn = scripted([[call("search_widgets", {"query": "open widgets"})] * 5])
    r = roundtrip(t, nd, fn, k=5)
    assert r.passed


def test_implicit_cell_fails_when_a_stated_arg_is_wrong(messy_specs) -> None:
    nd = [strip_descriptions(s) for s in messy_specs]
    t = task(
        register_style="terse/one_arg_implicit",
        gt_args={"query": "open widgets", "limit": 10},
    )
    fn = scripted([[call("search_widgets", {"query": "closed widgets"})] * 5])
    r = roundtrip(t, nd, fn, k=5)
    assert not r.passed


def test_implicit_cell_fails_when_verifier_recovers_nothing(messy_specs) -> None:
    """The subset bound: omitting more than the one implicit argument fails."""
    nd = [strip_descriptions(s) for s in messy_specs]
    t = task(
        register_style="terse/one_arg_implicit",
        gt_args={"query": "open widgets", "limit": 10},
    )
    fn = scripted([[call("search_widgets", {})] * 5])
    r = roundtrip(t, nd, fn, k=5)
    assert not r.passed


def test_all_stated_cells_still_require_exact_args(messy_specs) -> None:
    nd = [strip_descriptions(s) for s in messy_specs]
    t = task(register_style="terse/all_args_stated", gt_args={"query": "open widgets"})
    fn = scripted([[call("search_widgets", {})] * 5])
    r = roundtrip(t, nd, fn, k=5)
    assert not r.passed
