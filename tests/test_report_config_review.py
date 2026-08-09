from __future__ import annotations

import json

import pytest

from mcpopt.config import Config, independence_warning, load_config
from mcpopt.metrics import BootstrapResult, MetricSet
from mcpopt.models import GateResults, Provenance, TaskRecord, dump_jsonl, load_jsonl
from mcpopt.report import (
    ConditionResult,
    DevLeak,
    ReportScope,
    description_diff,
    edit_taxonomy_table,
    length_pressure,
    main_table,
    markdown_report,
    optimization_curve_data,
    transfer_matrix,
    write_log_jsonl,
    write_report,
)
from mcpopt.review.app import apply_decision, pending_items, render, review_stats


def metrics(sel=0.6) -> MetricSet:
    return MetricSet(sel, 0.5, 1.8, 0.2, 100, 5)


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #


def test_defaults_load_without_a_config_file(tmp_path) -> None:
    cfg = load_config(tmp_path / "absent.yaml")
    assert cfg.optimize.max_rounds == 8 and cfg.eval.review_budget == 0.20


def test_config_file_overrides_only_what_it_names(tmp_path) -> None:
    p = tmp_path / "mcpopt.yaml"
    p.write_text("server: npx:x\noptimize:\n  max_rounds: 3\nbudget_usd: 10\n")
    cfg = load_config(p)
    assert cfg.server == "npx:x"
    assert cfg.optimize.max_rounds == 3
    assert cfg.optimize.plateau_rounds == 3, "unnamed fields keep their defaults"
    assert cfg.budget_usd == 10


def test_ablation_flags_are_reachable_from_yaml(tmp_path) -> None:
    """E3 and E4 must be one config away, per experiments/README.md."""
    p = tmp_path / "e3.yaml"
    p.write_text("optimize:\n  gate_enabled: false\n  mode: single\n")
    cfg = load_config(p)
    opt = cfg.to_optimize_config()
    assert opt.gate_enabled is False and opt.mode == "single"


def test_same_provider_generator_and_verifier_warns() -> None:
    """Silence here would let the gate look independent when it is not."""
    cfg = Config()
    cfg.models.backtranslate = "xai/grok-4"
    cfg.models.roundtrip = "xai/grok-3"
    warning = independence_warning(cfg)
    assert warning is not None and "echo" in warning


def test_a_genuinely_independent_verifier_does_not_warn() -> None:
    cfg = Config()
    cfg.models.backtranslate = "xai/grok-4"
    cfg.models.roundtrip = "openai/gpt-4o"
    assert independence_warning(cfg) is None


def test_the_shipped_config_parses() -> None:
    cfg = load_config("mcpopt.yaml")
    assert cfg.optimize.desc_token_cap == 120
    assert cfg.classify_overrides == {"delete_repo": "destructive"}


# --------------------------------------------------------------------------- #
# Report scope: opt-dev must never reach the paper
# --------------------------------------------------------------------------- #


def test_paper_scope_refuses_opt_dev_results() -> None:
    """opt-dev is where the gate measures; reporting it is reporting the training signal."""
    results = [ConditionResult("optimized", "opt-dev", metrics())]
    with pytest.raises(DevLeak):
        main_table(results, scope=ReportScope.PAPER)


def test_diagnostic_scope_allows_opt_dev() -> None:
    results = [ConditionResult("optimized", "opt-dev", metrics())]
    assert "opt-dev" in main_table(results, scope=ReportScope.DIAGNOSTIC)


def test_paper_scope_allows_holdout_and_synthetic_test() -> None:
    results = [
        ConditionResult("optimized", "holdout", metrics()),
        ConditionResult("optimized", "synthetic-test", metrics()),
    ]
    assert "holdout" in main_table(results, scope=ReportScope.PAPER)


def test_markdown_report_enforces_scope_too() -> None:
    with pytest.raises(DevLeak):
        markdown_report("r", [ConditionResult("o", "dev", metrics())], scope=ReportScope.PAPER)


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #


def test_main_table_carries_the_confidence_interval() -> None:
    boot = BootstrapResult(4.2, 1.1, 7.3, 100, 10000)
    table = main_table(
        [ConditionResult("optimized", "holdout", metrics())],
        {"optimized:holdout": boot},
    )
    assert "+4.2" in table and "[+1.1, +7.3]" in table


def test_a_significant_result_is_starred() -> None:
    assert BootstrapResult(4.2, 1.1, 7.3, 100, 100).format().endswith("*")
    assert not BootstrapResult(1.0, -2.0, 4.0, 100, 100).format().endswith("*")


def test_transfer_matrix_has_a_row_per_model_and_column_per_server() -> None:
    deltas = {
        "gpt-4o": {"github": BootstrapResult(3.0, 1.0, 5.0, 50, 100)},
        "grok-3": {"github": BootstrapResult(-1.0, -4.0, 2.0, 50, 100)},
    }
    table = transfer_matrix(deltas)
    assert "gpt-4o" in table and "grok-3" in table and "github" in table


def test_edit_taxonomy_includes_rejected_candidates() -> None:
    """The rejections say what kind of edit does not work. That is half the signal."""
    rows = [
        {
            "round": 0,
            "cluster": "a -> b",
            "mode": "pair",
            "accepted": True,
            "deltas": {"selection": 5.0, "argument": 1.0},
            "reason": "ok",
        },
        {
            "round": 0,
            "cluster": "c -> d",
            "mode": "pair",
            "accepted": False,
            "deltas": {"selection": -3.0, "argument": 0.0},
            "reason": "regressed",
        },
    ]
    table = edit_taxonomy_table(rows)
    assert "+5.0" in table and "-3.0" in table
    assert "yes" in table and "no" in table


def test_eval_set_table_reports_the_flag_rate() -> None:
    table = eval_set_table_helper()
    assert "20.0%" in table


def eval_set_table_helper() -> str:
    from mcpopt.report import eval_set_table

    return eval_set_table(
        {
            "github": {
                "total": 200,
                "easy": 50,
                "med": 100,
                "hard": 50,
                "distractors": 5,
                "flag_rate": 0.2,
                "tier_c": 8,
            }
        }
    )


# --------------------------------------------------------------------------- #
# Diffs and length pressure
# --------------------------------------------------------------------------- #


def test_diff_lists_only_what_changed() -> None:
    diffs = description_diff({"a": "old", "b": "same"}, {"a": "new", "b": "same"})
    assert [d["tool"] for d in diffs] == ["a"]
    assert diffs[0]["before"] == "old" and diffs[0]["after"] == "new"


def test_length_pressure_answers_whether_it_just_got_longer() -> None:
    lp = length_pressure({"a": "x" * 40}, {"a": "x" * 80}, selection_delta=5.0)
    assert lp["tokens_added"] == 10
    assert lp["tokens_per_point"] == pytest.approx(2.0)


def test_length_pressure_is_undefined_without_a_gain() -> None:
    assert length_pressure({"a": "x"}, {"a": "x" * 100}, 0.0)["tokens_per_point"] is None


def test_curve_data_marks_the_rounds_where_something_was_accepted() -> None:
    data = optimization_curve_data([50.0, 55.0, 55.0], [0])
    assert data["rounds"] == [0, 1, 2] and data["accepted_at"] == [0]


# --------------------------------------------------------------------------- #
# Writing
# --------------------------------------------------------------------------- #


def test_report_writes_markdown_and_self_contained_html(tmp_path) -> None:
    md = markdown_report("run", [ConditionResult("baseline", "holdout", metrics())])
    written = write_report(tmp_path / "r.md", md)
    assert len(written) == 2
    html = (tmp_path / "r.html").read_text()
    assert "<html" in html
    assert "http" not in html, "a report must open offline years later"


def test_candidate_log_is_written_as_jsonl(tmp_path) -> None:
    p = write_log_jsonl(tmp_path / "c.jsonl", [{"round": 0, "accepted": True}])
    assert json.loads(p.read_text().strip())["accepted"] is True


# --------------------------------------------------------------------------- #
# Review queue
# --------------------------------------------------------------------------- #


def task(tid="t1", review="pending") -> TaskRecord:
    return TaskRecord(
        id=tid,
        nl_task="find the open widgets",
        gt_tool="search_widgets",
        gt_args={"query": "open"},
        review=review,
        gates=GateResults(roundtrip=False, entropy=0.2, schema_ok=True),
        provenance=Provenance(routing_rule="R2"),
    )


def test_only_pending_items_enter_the_queue() -> None:
    records = [task("a"), task("b", review="auto"), task("c")]
    assert [r.id for r in pending_items(records)] == ["a", "c"]


def test_accept_records_the_reviewer_and_timestamp() -> None:
    r = apply_decision(task(), "accept", "michael", now="2026-08-09T00:00:00Z")
    assert r.review == "accepted"
    assert r.provenance.models["reviewer"] == "michael"
    assert r.provenance.models["reviewed_at"] == "2026-08-09T00:00:00Z"


def test_an_edit_is_stored_as_edited_not_accepted() -> None:
    """The flag rate has to distinguish "generator was right" from "human fixed it"."""
    r = apply_decision(task(), "edit", "m", nl_task="better wording", gt_args={"query": "shut"})
    assert r.review == "edited"
    assert r.nl_task == "better wording" and r.gt_args == {"query": "shut"}


def test_reject_marks_the_item_without_deleting_it() -> None:
    r = apply_decision(task(), "reject", "m")
    assert r.review == "rejected" and r.nl_task


def test_an_unknown_decision_is_an_error() -> None:
    with pytest.raises(ValueError):
        apply_decision(task(), "maybe", "m")


def test_decisions_survive_a_jsonl_roundtrip(tmp_path) -> None:
    p = tmp_path / "e.jsonl"
    dump_jsonl([apply_decision(task(), "accept", "m")], str(p))
    assert load_jsonl(str(p))[0].review == "accepted"


def test_review_stats_count_every_state() -> None:
    records = [task("a"), task("b", review="auto"), task("c", review="rejected")]
    assert review_stats(records) == {"pending": 1, "auto": 1, "rejected": 1}


def test_the_page_shows_the_rule_that_flagged_the_item() -> None:
    page = render(task(), 1, 10, {})
    assert "R2" in page and "find the open widgets" in page


def test_an_empty_queue_renders_the_done_page() -> None:
    assert "Queue clear" in render(None, 1, 10, {"accepted": 5})


# --------------------------------------------------------------------------- #
# The review app's HTTP surface
# --------------------------------------------------------------------------- #


def _queue(tmp_path):
    from fastapi.testclient import TestClient

    from mcpopt.review.app import build_app

    p = tmp_path / "e.jsonl"
    dump_jsonl([task("a"), task("b"), task("c", review="auto")], str(p))
    return p, TestClient(build_app(p, reviewer="tester"))


def test_the_queue_serves_the_first_pending_item(tmp_path) -> None:
    _, client = _queue(tmp_path)
    body = client.get("/").text
    assert "find the open widgets" in body and "R2" in body


def test_a_decision_persists_immediately(tmp_path) -> None:
    """Nothing is held in memory: a crash mid-review must not lose the work."""
    path, client = _queue(tmp_path)
    client.post("/decide", data={"task_id": "a", "decision": "accept"}, follow_redirects=False)

    saved = {r.id: r for r in load_jsonl(str(path))}
    assert saved["a"].review == "accepted"
    assert saved["a"].provenance.models["reviewer"] == "tester"
    assert saved["b"].review == "pending", "other items are untouched"


def test_an_edit_saves_the_revised_task_and_args(tmp_path) -> None:
    path, client = _queue(tmp_path)
    client.post(
        "/decide",
        data={
            "task_id": "a",
            "decision": "edit",
            "nl_task": "which widgets are unresolved",
            "gt_args": json.dumps({"query": "unresolved"}),
        },
        follow_redirects=False,
    )
    saved = {r.id: r for r in load_jsonl(str(path))}["a"]
    assert saved.review == "edited"
    assert saved.nl_task == "which widgets are unresolved"
    assert saved.gt_args == {"query": "unresolved"}


def test_malformed_args_do_not_clobber_the_ground_truth(tmp_path) -> None:
    path, client = _queue(tmp_path)
    client.post(
        "/decide",
        data={"task_id": "a", "decision": "edit", "nl_task": "x", "gt_args": "not json"},
        follow_redirects=False,
    )
    saved = {r.id: r for r in load_jsonl(str(path))}["a"]
    assert saved.gt_args == {"query": "open"}


def test_the_queue_advances_and_then_reports_itself_clear(tmp_path) -> None:
    _, client = _queue(tmp_path)
    for tid in ("a", "b"):
        client.post("/decide", data={"task_id": tid, "decision": "accept"}, follow_redirects=False)
    assert "Queue clear" in client.get("/").text
