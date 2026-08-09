from __future__ import annotations

from mcpopt.models import (
    Classification,
    GateResults,
    TaskRecord,
    dump_jsonl,
    load_jsonl,
    task_id,
)


def test_task_record_roundtrips_through_jsonl(tmp_path) -> None:
    rec = TaskRecord(
        id="abc123",
        nl_task="show me the open widgets",
        gt_tool="search_widgets",
        gt_args={"query": "", "status": "open"},
        arg_tier="A",
        source="sampled",
        difficulty="med",
        gates=GateResults(roundtrip=True, entropy=0.2, schema_ok=True),
    )
    path = tmp_path / "e.jsonl"
    dump_jsonl([rec], str(path))
    assert load_jsonl(str(path)) == [rec]


def test_distractor_task_has_null_ground_truth_tool() -> None:
    rec = TaskRecord(id="d1", nl_task="what is the weather", gt_tool=None, source="distractor")
    assert rec.gt_tool is None and rec.source == "distractor"


def test_task_id_is_deterministic_and_order_independent() -> None:
    a = task_id({"tool": "x", "args": {"b": 1, "a": 2}})
    b = task_id({"args": {"a": 2, "b": 1}, "tool": "x"})
    assert a == b and len(a) == 12


def test_classification_values() -> None:
    assert {c.value for c in Classification} == {"read", "write", "destructive", "unknown"}
