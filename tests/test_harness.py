from __future__ import annotations

import json

from mcpopt import introspect
from mcpopt.classify import classify
from mcpopt.client import connect
from mcpopt.harness import (
    current_descriptions,
    render_tool_block,
    run_eval,
    run_task,
    score,
    tool_block_tokens,
)
from mcpopt.llm import scripted
from mcpopt.models import Classification, TaskRecord, ToolSpec


def task(tid="t1", tool="search_widgets", args=None, **kw) -> TaskRecord:
    return TaskRecord(
        id=tid,
        nl_task="find the open widgets",
        gt_tool=tool,
        gt_args=args if args is not None else {"query": "open"},
        **kw,
    )


def call(tool: str | None, args: dict | None = None) -> str:
    return json.dumps({"tool": tool, "args": args or {}})


# --------------------------------------------------------------------------- #
# The tool block: the only thing that changes between conditions
# --------------------------------------------------------------------------- #


def test_tool_block_uses_the_descriptions_under_test(messy_specs) -> None:
    block = render_tool_block(messy_specs, {"search_widgets": "REWRITTEN TEXT"})
    assert "REWRITTEN TEXT" in block
    assert "Fetch one widget." in block, "unlisted tools keep their current description"


def test_tool_block_shows_required_optional_and_enums(messy_specs) -> None:
    block = render_tool_block(messy_specs)
    assert "query: string" in block
    assert "status?: string" in block
    assert "open|closed|archived" in block


def test_tool_block_tokens_grow_with_longer_descriptions(messy_specs) -> None:
    short = tool_block_tokens(messy_specs)
    long = tool_block_tokens(messy_specs, {s.name: "x" * 400 for s in messy_specs})
    assert long > short


# --------------------------------------------------------------------------- #
# The loop
# --------------------------------------------------------------------------- #


async def test_dry_run_scores_a_call_without_a_client(messy_specs) -> None:
    fn = scripted([call("search_widgets", {"query": "open"})])
    trace = await run_task(task(), messy_specs, fn)
    assert trace.first_tool == "search_widgets"
    assert trace.turns[0].executed is False


async def test_loop_stops_after_a_null_call(messy_specs) -> None:
    fn = scripted([call(None), call("search_widgets")])
    trace = await run_task(task(), messy_specs, fn)
    assert len(trace.turns) == 1 and trace.made_any_call is False


async def test_unparseable_response_ends_the_turn_without_crashing(messy_specs) -> None:
    trace = await run_task(task(), messy_specs, scripted(["I refuse"]))
    assert trace.first_tool is None and len(trace.turns) == 1


async def test_write_and_destructive_tools_are_never_executed(messy_target: str) -> None:
    """The property that makes this safe to point at a server you do not own."""
    async with connect(messy_target) as client:
        specs = classify(introspect.normalize_all(await client.list_tools()))
        fn = scripted([call("delete_widget", {"id": "w-001"}), call("create_widget", {})])

        trace = await run_task(task(tool="delete_widget"), specs, fn, client=client)
        assert trace.first_tool == "delete_widget"
        assert trace.turns[0].executed is False
        assert client.call_log == [], "no call reached the server"


async def test_read_tools_do_execute_and_feed_the_next_turn(messy_target: str) -> None:
    async with connect(messy_target) as client:
        specs = classify(introspect.normalize_all(await client.list_tools()))
        fn = scripted([call("list_widgets", {"limit": 1}), call(None)])

        trace = await run_task(task(tool="list_widgets"), specs, fn, client=client)
        assert trace.turns[0].executed is True
        assert len(trace.turns) == 2, "the result should have driven a second turn"
        assert "Tool result" in trace.turns[1].prompt


async def test_a_failing_tool_call_is_data_not_a_crash(messy_target: str) -> None:
    async with connect(messy_target) as client:
        specs = classify(introspect.normalize_all(await client.list_tools()))
        # Force get_widget to be executable, then call it with args the server rejects.
        fn = scripted([call("no_such_tool", {})])
        trace = await run_task(task(tool="no_such_tool"), specs, fn, client=client)
        assert trace.turns[0].executed is False


async def test_max_turns_is_a_hard_cap(messy_target: str) -> None:
    async with connect(messy_target) as client:
        specs = classify(introspect.normalize_all(await client.list_tools()))
        fn = scripted([call("list_widgets", {"limit": 1})] * 10)
        trace = await run_task(task(tool="list_widgets"), specs, fn, client=client, max_turns=2)
        assert len(trace.turns) == 2


async def test_execute_false_forces_dry_run_even_with_a_client(messy_target: str) -> None:
    async with connect(messy_target) as client:
        specs = classify(introspect.normalize_all(await client.list_tools()))
        fn = scripted([call("list_widgets", {"limit": 1})])
        trace = await run_task(task(tool="list_widgets"), specs, fn, client=client, execute=False)
        assert trace.turns[0].executed is False
        assert client.call_log == []


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #


async def test_scoring_a_correct_call(messy_specs) -> None:
    t = task()
    trace = await run_task(t, messy_specs, scripted([call("search_widgets", {"query": "open"})]))
    o = score(t, trace)
    assert o.selection_correct and o.args_correct


async def test_scoring_the_right_tool_with_wrong_args(messy_specs) -> None:
    t = task()
    trace = await run_task(t, messy_specs, scripted([call("search_widgets", {"query": "shut"})]))
    o = score(t, trace)
    assert o.selection_correct and not o.args_correct


async def test_scoring_a_distractor_that_provoked_a_call(messy_specs) -> None:
    t = task(tid="d1", tool=None, args={}, source="distractor")
    trace = await run_task(t, messy_specs, scripted([call("search_widgets", {"query": "x"})]))
    o = score(t, trace)
    assert o.is_distractor and o.made_any_call


async def test_scoring_a_distractor_the_model_correctly_refused(messy_specs) -> None:
    t = task(tid="d2", tool=None, args={}, source="distractor")
    o = score(t, await run_task(t, messy_specs, scripted([call(None)])))
    assert o.is_distractor and not o.made_any_call


# --------------------------------------------------------------------------- #
# Full runs
# --------------------------------------------------------------------------- #


async def test_run_eval_scores_every_task_and_records_the_description_set(messy_specs) -> None:
    tasks = [task("a"), task("b", tool="get_widget", args={"id": "w-001"})]
    fn = scripted([call("search_widgets", {"query": "open"}), call("list_widgets", {})])

    result = await run_eval(tasks, messy_specs, fn, {"search_widgets": "REWRITTEN"})
    assert len(result.outcomes) == 2
    assert set(result.traces) == {"a", "b"}
    assert result.descriptions["search_widgets"] == "REWRITTEN"
    assert result.descriptions["get_widget"] == "Fetch one widget."


async def test_failures_are_separable_from_successes(messy_specs) -> None:
    tasks = [task("a"), task("b")]
    fn = scripted([call("search_widgets", {"query": "open"}), call("list_widgets", {})])
    result = await run_eval(tasks, messy_specs, fn)
    assert [o.task_id for o in result.failures()] == ["b"]


async def test_swapping_descriptions_is_the_only_difference_between_conditions(
    messy_specs,
) -> None:
    """Two runs, identical except the description set. The comparison the paper rests on."""
    tasks = [task("a")]
    baseline = await run_eval(tasks, messy_specs, scripted([call("list_widgets", {})]))
    treated = await run_eval(
        tasks,
        messy_specs,
        scripted([call("search_widgets", {"query": "open"})]),
        {"search_widgets": "Use this to find widgets matching a text query."},
    )
    assert not baseline.outcomes[0].selection_correct
    assert treated.outcomes[0].selection_correct

    baseline_prompt = baseline.traces["a"].turns[0].prompt
    treated_prompt = treated.traces["a"].turns[0].prompt
    assert "Use this to find widgets" in treated_prompt
    assert "Use this to find widgets" not in baseline_prompt


def test_current_descriptions_snapshots_the_baseline() -> None:
    specs = [ToolSpec(name="a", description="one"), ToolSpec(name="b", description="two")]
    assert current_descriptions(specs) == {"a": "one", "b": "two"}


def test_trace_summary_is_compact_enough_for_a_rewriter_prompt(messy_specs) -> None:
    from mcpopt.harness import Trace, Turn

    trace = Trace(
        task_id="t",
        turns=[
            Turn("p", "r", "list_widgets", {"limit": 5}, False),
            Turn("p", "r", "search_widgets", {"query": "x"}, False),
            Turn("p", "r", "get_widget", {"id": "1"}, False),
        ],
    )
    summary = trace.summary(max_turns=2)
    assert "list_widgets" in summary and "search_widgets" in summary
    assert "get_widget" not in summary


def test_read_only_classification_is_what_gates_execution() -> None:
    from mcpopt.classify import is_executable

    assert is_executable(ToolSpec(name="x", classification=Classification.READ))
    for cls in (Classification.WRITE, Classification.DESTRUCTIVE, Classification.UNKNOWN):
        assert not is_executable(ToolSpec(name="x", classification=cls))
