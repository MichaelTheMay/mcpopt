from __future__ import annotations

from mcpopt.classify import (
    classify,
    executable,
    heuristic_classify,
    is_executable,
    llm_classify,
)
from mcpopt.llm import scripted
from mcpopt.models import Classification, ToolSpec


def test_heuristics_cover_the_three_verb_families() -> None:
    assert heuristic_classify("list_issues") is Classification.READ
    assert heuristic_classify("create_issue") is Classification.WRITE
    assert heuristic_classify("delete_repo") is Classification.DESTRUCTIVE


def test_heuristics_split_camel_and_kebab_case() -> None:
    assert heuristic_classify("searchWidgets") is Classification.READ
    assert heuristic_classify("delete-branch") is Classification.DESTRUCTIVE


def test_destructive_wins_over_write_and_read() -> None:
    assert heuristic_classify("update_and_delete_rows") is Classification.DESTRUCTIVE
    assert heuristic_classify("get_or_create_session") is Classification.WRITE


def test_unrecognized_verb_is_unknown() -> None:
    assert heuristic_classify("frobnicate_widget") is Classification.UNKNOWN


def test_llm_pass_only_runs_for_ambiguous_names() -> None:
    fn = scripted(["destructive"])
    specs = [ToolSpec(name="list_things"), ToolSpec(name="frobnicate")]
    classify(specs, completion=fn)
    assert len(fn.calls) == 1, "the LLM must not be consulted for names heuristics resolved"
    assert specs[0].classification is Classification.READ
    assert specs[1].classification is Classification.DESTRUCTIVE


def test_llm_classify_reads_the_answer_out_of_prose() -> None:
    spec = ToolSpec(name="frobnicate")
    assert llm_classify(spec, scripted(["I think this is write."])) is Classification.WRITE
    assert llm_classify(spec, scripted(["nonsense"])) is Classification.UNKNOWN


def test_overrides_beat_both_passes() -> None:
    specs = [ToolSpec(name="list_issues")]
    classify(specs, overrides={"list_issues": "destructive"})
    assert specs[0].classification is Classification.DESTRUCTIVE


def test_unresolvable_tools_default_to_write_not_read() -> None:
    """An unclassifiable tool must never become executable by default."""
    specs = classify([ToolSpec(name="frobnicate")], completion=scripted(["???"]))
    assert specs[0].classification is Classification.WRITE
    assert not is_executable(specs[0])


def test_only_read_tools_are_executable() -> None:
    specs = classify(
        [
            ToolSpec(name="list_widgets"),
            ToolSpec(name="create_widget"),
            ToolSpec(name="delete_widget"),
        ]
    )
    assert [s.name for s in executable(specs)] == ["list_widgets"]


def test_classifies_the_fixture_server(messy_specs: list[ToolSpec]) -> None:
    classify(messy_specs)
    by_name = {s.name: s.classification for s in messy_specs}
    assert by_name["list_widgets"] is Classification.READ
    assert by_name["search_widgets"] is Classification.READ
    assert by_name["get_widget"] is Classification.READ
    assert by_name["create_widget"] is Classification.WRITE
    assert by_name["delete_widget"] is Classification.DESTRUCTIVE
