"""The optimizer. These tests defend the claims the paper makes about itself."""

from __future__ import annotations

import json

import pytest

from mcpopt.harness import Trace, Turn
from mcpopt.llm import scripted
from mcpopt.metrics import TaskOutcome
from mcpopt.models import ParamSpec, TaskRecord, ToolSpec
from mcpopt.optimize.accept import Deltas, gate, neighbor_regression
from mcpopt.optimize.cluster import (
    cluster_failures,
    failure_signature,
    neighbors_of,
    successes_for,
)
from mcpopt.optimize.loop import OptimizeConfig, optimize
from mcpopt.optimize.rewrite import (
    Candidate,
    apply_candidate,
    propose,
    validate,
    validate_candidate,
)
from mcpopt.optimize.split import HoldoutLeak, split_synthetic, stratum_balance

SPECS = [
    ToolSpec(
        name="list_issues",
        description="List issues.",
        params=[ParamSpec(name="repo", required=True), ParamSpec(name="state")],
    ),
    ToolSpec(
        name="list_prs",
        description="List pull requests.",
        params=[ParamSpec(name="repo", required=True), ParamSpec(name="state")],
    ),
    ToolSpec(
        name="search_code",
        description="Search code.",
        params=[ParamSpec(name="query", required=True)],
    ),
]


def outcome(tid, gt="list_issues", got="list_issues", gt_args=None, got_args=None, **kw):
    return TaskOutcome(
        task_id=tid,
        gt_tool=gt,
        first_tool=got,
        gt_args=gt_args if gt_args is not None else {"repo": "acme/x"},
        emitted_args=got_args if got_args is not None else {"repo": "acme/x"},
        made_any_call=got is not None,
        **kw,
    )


# --------------------------------------------------------------------------- #
# Splits
# --------------------------------------------------------------------------- #


def synth(n, difficulty="med", source="sampled"):
    return [
        TaskRecord(
            id=f"{source}-{difficulty}-{i}",
            nl_task="t",
            gt_tool="list_issues",
            difficulty=difficulty,
            source=source,
        )
        for i in range(n)
    ]


def test_split_is_roughly_seventy_thirty() -> None:
    train, dev = split_synthetic(synth(100), seed=1)
    assert len(train) == 70 and len(dev) == 30


def test_split_is_stratified_by_difficulty_and_source() -> None:
    tasks = synth(20, "hard") + synth(20, "easy") + synth(20, "med", "confusion")
    balance = stratum_balance(*split_synthetic(tasks, seed=1))
    assert len(balance) == 3
    for train_n, dev_n in balance.values():
        assert train_n > 0 and dev_n > 0, "every stratum must appear on both sides"
        assert train_n == 14 and dev_n == 6


def test_a_tiny_stratum_still_lands_on_both_sides() -> None:
    balance = stratum_balance(*split_synthetic(synth(2, "hard"), seed=1))
    assert balance[("hard", "sampled")] == (1, 1)


def test_split_is_a_partition_with_no_overlap() -> None:
    train, dev = split_synthetic(synth(50), seed=3)
    assert not {t.id for t in train} & {d.id for d in dev}
    assert len(train) + len(dev) == 50


def test_split_is_seed_reproducible() -> None:
    a = [t.id for t in split_synthetic(synth(50), seed=9)[0]]
    b = [t.id for t in split_synthetic(synth(50), seed=9)[0]]
    assert a == b


def test_holdout_leaking_into_a_split_is_an_error_not_a_filter() -> None:
    """Silently dropping it would hide that a caller mixed the sets."""
    tasks = synth(10) + synth(5, source="holdout")
    with pytest.raises(HoldoutLeak):
        split_synthetic(tasks)


# --------------------------------------------------------------------------- #
# Clustering
# --------------------------------------------------------------------------- #


def test_a_correct_call_has_no_failure_signature() -> None:
    assert failure_signature(outcome("a")) is None


def test_selection_errors_key_on_the_ordered_pair() -> None:
    """The (wanted, chosen) pair is exactly what a pair-wise rewrite addresses."""
    sig = failure_signature(outcome("a", gt="list_issues", got="list_prs"))
    assert sig == ("selection", ("list_issues", "list_prs"))


def test_argument_errors_key_on_tool_and_the_divergent_param() -> None:
    sig = failure_signature(
        outcome(
            "a",
            gt_args={"repo": "acme/x", "state": "open"},
            got_args={"repo": "acme/x", "state": "closed"},
        )
    )
    assert sig == ("argument", ("list_issues", "state"))


def test_a_distractor_that_provoked_a_call_clusters_as_a_selection_error() -> None:
    sig = failure_signature(outcome("d", gt=None, got="list_issues"))
    assert sig is not None and sig[0] == "selection" and sig[1][0] == "<refuse>"


def test_a_correctly_refused_distractor_is_not_a_failure() -> None:
    assert failure_signature(outcome("d", gt=None, got=None)) is None


def test_repeated_confusions_collapse_into_one_weighted_cluster() -> None:
    outcomes = [outcome(str(i), got="list_prs") for i in range(20)]
    clusters = cluster_failures(outcomes)
    assert len(clusters) == 1 and clusters[0].size == 20


def test_selection_errors_outrank_more_frequent_argument_errors() -> None:
    """Wrong tool wastes the turn; wrong args at least got the intent right."""
    outcomes = [outcome(f"s{i}", got="list_prs") for i in range(5)] + [
        outcome(f"a{i}", got_args={"repo": "wrong"}) for i in range(8)
    ]
    clusters = cluster_failures(outcomes)
    assert clusters[0].kind == "selection"
    assert clusters[0].rank == 10.0 and clusters[1].rank == 8.0


def test_cluster_ordering_is_deterministic_for_equal_ranks() -> None:
    outcomes = [outcome("a", got="list_prs"), outcome("b", gt="list_prs", got="list_issues")]
    first = [c.label() for c in cluster_failures(outcomes)]
    second = [c.label() for c in cluster_failures(outcomes)]
    assert first == second


def test_cluster_carries_transcripts_for_the_rewriter() -> None:
    trace = Trace("a", [Turn("p", "r", "list_prs", {"repo": "acme/x"}, False)])
    clusters = cluster_failures([outcome("a", got="list_prs")], {"a": trace})
    transcripts = clusters[0].transcripts()
    assert "list_issues" in transcripts[0] and "list_prs" in transcripts[0]


def test_successes_give_the_rewriter_something_to_preserve() -> None:
    outcomes = [outcome("a"), outcome("b"), outcome("c", got="list_prs")]
    assert len(successes_for("list_issues", outcomes)) == 2


def test_neighbors_finds_every_cluster_touching_a_tool() -> None:
    clusters = cluster_failures(
        [outcome("a", got="list_prs"), outcome("b", gt="search_code", got="list_prs")]
    )
    assert len(neighbors_of("list_prs", clusters)) == 2
    assert len(neighbors_of("search_code", clusters)) == 1


# --------------------------------------------------------------------------- #
# Constraints as validators, not prompt text
# --------------------------------------------------------------------------- #


def test_a_reasonable_rewrite_passes() -> None:
    assert validate_candidate(SPECS[0], "List issues in a repo. Use state to filter.") == []


def test_an_empty_rewrite_is_rejected() -> None:
    assert [v.kind for v in validate_candidate(SPECS[0], "   ")] == ["empty"]


def test_the_token_cap_is_enforced_in_code() -> None:
    """A cap that lives only in the prompt is a suggestion."""
    kinds = [v.kind for v in validate_candidate(SPECS[0], "word " * 600)]
    assert "too_long" in kinds


def test_a_rewrite_claiming_a_parameter_the_schema_lacks_is_rejected() -> None:
    """The failure mode this exists for: descriptions that promise capabilities."""
    kinds = [
        v.kind
        for v in validate_candidate(
            SPECS[0], "List issues. Filter with `sort_order` and `since_date`."
        )
    ]
    assert "invented_capability" in kinds


def test_referencing_a_real_parameter_is_fine() -> None:
    assert validate_candidate(SPECS[0], "List issues. Filter with `state`.") == []


def test_nested_parameters_count_as_declared() -> None:
    spec = ToolSpec(
        name="create",
        params=[ParamSpec(name="widget", type="object", children=[ParamSpec(name="owner_email")])],
    )
    assert validate_candidate(spec, "Create a widget. Set `owner_email`.") == []


def test_the_whole_block_has_a_budget_too() -> None:
    """Individually-legal rewrites can still blow the tool block."""
    candidate = Candidate(
        descriptions={s.name: "word " * 100 for s in SPECS},
        cluster_label="c",
        mode="pair",
        round_index=0,
    )
    kinds = [v.kind for v in validate(SPECS, candidate, block_cap=50).violations]
    assert "block_too_long" in kinds


def test_a_rewrite_for_an_unknown_tool_is_rejected() -> None:
    candidate = Candidate(
        descriptions={"not_a_tool": "hello"}, cluster_label="c", mode="single", round_index=0
    )
    assert [v.kind for v in validate(SPECS, candidate).violations] == ["unknown_tool"]


# --------------------------------------------------------------------------- #
# Proposing rewrites
# --------------------------------------------------------------------------- #


def pair_response(a="Use for issues, not pull requests.", b="Use for pull requests, not issues."):
    return json.dumps({"a": a, "b": b})


def test_pair_mode_rewrites_both_sides_of_a_confusion() -> None:
    cluster = cluster_failures([outcome("a", got="list_prs")])[0]
    fn = scripted([[pair_response()]])
    candidates = propose(cluster, SPECS, {}, fn, n=1)
    assert candidates[0].mode == "pair"
    assert set(candidates[0].descriptions) == {"list_issues", "list_prs"}


def test_single_mode_is_a_flag_so_e4_can_ablate_it() -> None:
    cluster = cluster_failures([outcome("a", got="list_prs")])[0]
    fn = scripted([[json.dumps({"description": "List issues only."})]])
    candidates = propose(cluster, SPECS, {}, fn, n=1, mode="single")
    assert candidates[0].mode == "single"
    assert set(candidates[0].descriptions) == {"list_issues"}


def test_argument_clusters_always_rewrite_a_single_tool() -> None:
    cluster = cluster_failures([outcome("a", got_args={"repo": "wrong"})])[0]
    fn = scripted([[json.dumps({"description": "List issues in `repo`."})]])
    candidates = propose(cluster, SPECS, {}, fn, n=1, mode="pair")
    assert candidates[0].mode == "single"


def test_the_rewriter_sees_failures_and_successes() -> None:
    trace = Trace("a", [Turn("p", "r", "list_prs", {}, False)])
    cluster = cluster_failures([outcome("a", got="list_prs")], {"a": trace})[0]
    fn = scripted([[pair_response()]])
    propose(
        cluster, SPECS, {}, fn, successes={"list_issues": ["list_issues({'repo': 'acme/x'})"]}, n=1
    )
    prompt = fn.calls[0]["prompt"]
    assert "list_prs" in prompt
    assert "acme/x" in prompt


def test_invalid_candidates_are_returned_not_dropped() -> None:
    """The gate log needs every proposal, including the ones that broke a rule."""
    cluster = cluster_failures([outcome("a", got="list_prs")])[0]
    fn = scripted([[pair_response(a="word " * 600)]])
    candidates = propose(cluster, SPECS, {}, fn, n=1)
    assert len(candidates) == 1 and not candidates[0].valid


def test_unparseable_rewrites_are_skipped() -> None:
    cluster = cluster_failures([outcome("a", got="list_prs")])[0]
    candidates = propose(cluster, SPECS, {}, scripted([["I cannot do that"]]), n=1)
    assert candidates == []


def test_applying_a_candidate_never_mutates_the_current_set() -> None:
    current = {"list_issues": "old"}
    candidate = Candidate({"list_issues": "new"}, "c", "single", 0)
    assert apply_candidate(current, candidate) == {"list_issues": "new"}
    assert current == {"list_issues": "old"}


# --------------------------------------------------------------------------- #
# The acceptance gate
# --------------------------------------------------------------------------- #


def make_eval(correct_ids: set[str], all_ids: list[str]):
    def _eval(_descriptions):
        return [
            outcome(tid, got="list_issues" if tid in correct_ids else "list_prs") for tid in all_ids
        ]

    return _eval


def valid_candidate(**desc) -> Candidate:
    return validate(SPECS, Candidate(desc or {"list_issues": "Better."}, "c", "pair", 0))


def test_a_clear_improvement_is_accepted() -> None:
    ids = [str(i) for i in range(10)]
    baseline = make_eval({"0"}, ids)(None)
    verdict = gate(valid_candidate(), {}, baseline, make_eval(set(ids), ids))
    assert verdict.accepted and verdict.deltas.selection == pytest.approx(90.0)


def test_a_gain_below_the_bar_is_rejected() -> None:
    """The bar exists so noise cannot ratchet the descriptions."""
    ids = [str(i) for i in range(100)]
    baseline = make_eval(set(ids[:50]), ids)(None)
    verdict = gate(valid_candidate(), {}, baseline, make_eval(set(ids[:51]), ids))
    assert not verdict.accepted and "below the" in verdict.reason


def test_a_regression_is_rejected() -> None:
    ids = [str(i) for i in range(10)]
    baseline = make_eval(set(ids), ids)(None)
    verdict = gate(valid_candidate(), {}, baseline, make_eval({"0"}, ids))
    assert not verdict.accepted


def test_an_invalid_candidate_never_reaches_measurement() -> None:
    called = []

    def _eval(d):
        called.append(d)
        return []

    bad = validate(SPECS, Candidate({"list_issues": "word " * 600}, "c", "pair", 0))
    verdict = gate(bad, {}, [], _eval)
    assert not verdict.accepted and not called
    assert "too_long" in verdict.reason


def test_gate_disabled_accepts_a_regression_and_still_logs_it() -> None:
    """E3: with the gate off the loop accepts its own suggestions. That is the point."""
    ids = [str(i) for i in range(10)]
    baseline = make_eval(set(ids), ids)(None)
    verdict = gate(valid_candidate(), {}, baseline, make_eval(set(), ids), enabled=False)
    assert verdict.accepted
    assert verdict.deltas.selection < 0, "the damage is measured even though it is accepted"


def test_neighbor_regression_surfaces_collateral_damage() -> None:
    """Sharpening X against Y can blur X against Z. Aggregates hide that."""
    baseline = [outcome("a", gt="search_code", got="search_code")]
    treated = [outcome("a", gt="search_code", got="list_prs")]
    candidate = Candidate({"list_issues": "x", "list_prs": "y"}, "c", "pair", 0)
    assert neighbor_regression(candidate, baseline, treated) == {"search_code": -100.0}


def test_neighbor_regression_ignores_the_tools_that_were_edited() -> None:
    baseline = [outcome("a", gt="list_issues", got="list_issues")]
    treated = [outcome("a", gt="list_issues", got="list_prs")]
    candidate = Candidate({"list_issues": "x"}, "c", "single", 0)
    assert neighbor_regression(candidate, baseline, treated) == {}


def test_a_candidate_that_wins_overall_but_wrecks_a_neighbor_is_rejected() -> None:
    ids = [str(i) for i in range(10)]

    def baseline_eval(_d):
        return [outcome(t, got="list_prs") for t in ids[:8]] + [
            outcome(t, gt="search_code", got="search_code") for t in ids[8:]
        ]

    def treated_eval(_d):
        # Aggregate selection climbs 20 -> 80 points, which clears the gain bar
        # comfortably. Only the per-tool view shows search_code went to zero.
        return [outcome(t, got="list_issues") for t in ids[:8]] + [
            outcome(t, gt="search_code", got="list_prs") for t in ids[8:]
        ]

    verdict = gate(valid_candidate(), {}, baseline_eval(None), treated_eval)
    assert not verdict.accepted and "neighbor regression" in verdict.reason


def test_deltas_are_signed_so_positive_always_means_better() -> None:
    from mcpopt.metrics import MetricSet

    worse = MetricSet(0.5, 0.5, 3.0, 0.4, 10, 5)
    better = MetricSet(0.6, 0.6, 2.0, 0.2, 10, 5)
    d = Deltas.between(worse, better)
    assert d.selection > 0 and d.argument > 0 and d.calls > 0 and d.unnecessary > 0
    assert d.worst_regression() == 0.0


def test_verdicts_serialize_into_the_papers_edit_taxonomy_row() -> None:
    ids = [str(i) for i in range(10)]
    verdict = gate(valid_candidate(), {}, make_eval({"0"}, ids)(None), make_eval(set(ids), ids))
    row = verdict.as_row()
    assert set(row) >= {"round", "cluster", "mode", "accepted", "reason", "deltas", "descriptions"}
    assert row["deltas"]["selection"] == pytest.approx(90.0)


# --------------------------------------------------------------------------- #
# The loop
# --------------------------------------------------------------------------- #


def test_the_loop_stops_when_there_is_nothing_left_to_fix() -> None:
    def perfect(_d):
        return [outcome(str(i)) for i in range(5)]

    result = optimize(SPECS, perfect, perfect, scripted([]))
    assert result.stopped_because == "no failures left to cluster"
    assert result.changed_tools() == []


def test_the_loop_stops_at_a_plateau_and_records_it() -> None:
    """A plateau is a result: it is where rewriting stops buying accuracy."""
    ids = [str(i) for i in range(10)]

    def stuck(_d):
        return [outcome(t, got="list_prs") for t in ids]

    cfg = OptimizeConfig(max_rounds=8, plateau_rounds=2, clusters_per_round=1)
    result = optimize(SPECS, stuck, stuck, scripted([[pair_response()]] * 20), config=cfg)
    assert "plateau" in result.stopped_because
    assert len(result.rounds) == 2


def test_the_loop_respects_the_round_cap() -> None:
    ids = [str(i) for i in range(10)]
    calls = {"n": 0}

    def improving(_d):
        # Never plateaus: each call reports one more correct task.
        calls["n"] += 1
        k = min(calls["n"], len(ids))
        return [outcome(t, got="list_issues" if i < k else "list_prs") for i, t in enumerate(ids)]

    cfg = OptimizeConfig(max_rounds=2, clusters_per_round=1)
    result = optimize(SPECS, improving, improving, scripted([[pair_response()]] * 40), config=cfg)
    assert len(result.rounds) == 2 and "cap" in result.stopped_because


def test_every_candidate_is_logged_whether_or_not_it_was_accepted() -> None:
    """Keeping only the winners would leave the analysis section with no data."""
    ids = [str(i) for i in range(10)]

    def stuck(_d):
        return [outcome(t, got="list_prs") for t in ids]

    cfg = OptimizeConfig(max_rounds=1, clusters_per_round=1, candidates_per_round=3)
    result = optimize(
        SPECS, stuck, stuck, scripted([[pair_response(), pair_response(), "garbage"]]), config=cfg
    )
    rows = result.log_rows()
    assert len(rows) == 2, "both parseable candidates logged"
    assert all(r["accepted"] is False for r in rows)
    assert all(r["deltas"] is not None for r in rows), "rejected candidates keep their measurements"


def test_the_curve_records_dev_accuracy_per_round() -> None:
    ids = [str(i) for i in range(10)]

    def half(_d):
        return [outcome(t, got="list_issues" if i < 5 else "list_prs") for i, t in enumerate(ids)]

    cfg = OptimizeConfig(max_rounds=1, clusters_per_round=1)
    result = optimize(SPECS, half, half, scripted([[pair_response()]]), config=cfg)
    assert result.curve == [50.0]


def test_gate_off_is_config_not_a_fork() -> None:
    """E3 must be one YAML away, not a code path that drifts from the real loop."""
    ids = [str(i) for i in range(10)]

    def stuck(_d):
        return [outcome(t, got="list_prs") for t in ids]

    cfg = OptimizeConfig(max_rounds=1, clusters_per_round=1, gate_enabled=False)
    result = optimize(SPECS, stuck, stuck, scripted([[pair_response()]]), config=cfg)
    assert result.accepted_verdicts, "with the gate off, a non-improving rewrite is accepted"
    assert result.changed_tools() == ["list_issues", "list_prs"]


def test_single_tool_mode_is_config_not_a_fork() -> None:
    ids = [str(i) for i in range(10)]

    def stuck(_d):
        return [outcome(t, got="list_prs") for t in ids]

    cfg = OptimizeConfig(max_rounds=1, clusters_per_round=1, mode="single", gate_enabled=False)
    single = json.dumps({"description": "List issues only, never pull requests."})
    result = optimize(SPECS, stuck, stuck, scripted([[single]]), config=cfg)
    assert result.changed_tools() == ["list_issues"]


def test_baseline_descriptions_are_preserved_for_the_before_after_diff() -> None:
    def perfect(_d):
        return [outcome(str(i)) for i in range(5)]

    result = optimize(SPECS, perfect, perfect, scripted([]))
    assert result.baseline_descriptions["list_issues"] == "List issues."


def test_pair_rewrites_may_name_their_sibling_tool() -> None:
    """'Use X instead of Y' is the point of pair-wise rewriting; the
    invented-capability check must not reject the sibling's snake_case name."""
    text = "List issues. For a single issue use get_issue instead."
    assert validate_candidate(SPECS[0], text, known_names=["list_issues", "get_issue"]) == []
    kinds = [v.kind for v in validate_candidate(SPECS[0], text)]
    assert "invented_capability" in kinds  # without the allowlist it still fires


def test_invented_snake_case_params_are_still_rejected_with_allowlist() -> None:
    kinds = [
        v.kind
        for v in validate_candidate(
            SPECS[0], "Filter with magic_flag.", known_names=["list_issues"]
        )
    ]
    assert kinds == ["invented_capability"]
