from __future__ import annotations

import random

import pytest

from mcpopt.classify import classify
from mcpopt.client import connect
from mcpopt.ground import (
    ValuePool,
    ground_args,
    harvest_values,
    load_seed,
    permissive_args,
    semantic_type,
    tier_a_harvest,
    tier_c_value,
)
from mcpopt.llm import scripted
from mcpopt.models import ParamSpec, ToolSpec


def param(name: str, **kw) -> ParamSpec:
    return ParamSpec(name=name, **kw)


# --------------------------------------------------------------------------- #
# Semantic typing
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("path", "path"),
        ("file_path", "path"),
        ("user_id", "user_id"),
        ("assignee", "user_id"),
        ("repo", "repo"),
        ("branch", "branch"),
        ("query", "query"),
        ("created_at", "date"),
    ],
)
def test_semantic_type_from_param_name(name: str, expected: str) -> None:
    assert semantic_type(param(name)) == expected


def test_format_beats_name_when_both_are_present() -> None:
    assert semantic_type(param("contact", format="email")) == "email"


def test_unrecognized_params_get_a_distinct_bucket() -> None:
    """Two unrelated params must not share a pool, or values get crossed."""
    assert semantic_type(param("frobnicator")) != semantic_type(param("widgetizer"))


# --------------------------------------------------------------------------- #
# ValuePool
# --------------------------------------------------------------------------- #


def test_pool_deduplicates_and_remembers_the_first_tier() -> None:
    pool = ValuePool()
    pool.add("id", "w-001", "A")
    pool.add("id", "w-001", "B")
    pool.add("id", "w-002", "B")
    assert pool.values["id"] == ["w-001", "w-002"]
    assert pool.get("id")[1] == "A"
    assert len(pool) == 2


def test_pool_ignores_empty_values() -> None:
    pool = ValuePool()
    pool.add("id", None, "A")
    pool.add("id", "", "A")
    assert len(pool) == 0


def test_pool_miss_returns_none() -> None:
    assert ValuePool().get("nothing") is None


# --------------------------------------------------------------------------- #
# Tier A
# --------------------------------------------------------------------------- #


def test_permissive_args_satisfy_required_params_without_committing(messy_specs) -> None:
    listing = messy_specs[0]
    assert permissive_args(listing)["limit"] == 20

    search = next(s for s in messy_specs if s.name == "search_widgets")
    args = permissive_args(search)
    assert args["query"] == ""


def test_harvest_walks_nested_payloads() -> None:
    pool = ValuePool()
    harvest_values(
        {"items": [{"id": "w-001", "owner": {"user_id": "u-9"}, "path": "/a/b.txt"}]}, pool
    )
    assert "w-001" in pool.values["id"]
    assert "u-9" in pool.values["user_id"]
    assert "/a/b.txt" in pool.values["path"]


def test_harvest_stops_at_a_depth_limit() -> None:
    deep: dict = {"id": "leaf"}
    for _ in range(12):
        deep = {"nest": deep}
    pool = ValuePool()
    harvest_values(deep, pool)
    assert len(pool) == 0


async def test_tier_a_calls_only_read_tools_and_respects_the_cap(messy_target: str) -> None:
    """The pipeline must never execute a write or destructive tool, at any tier."""
    from mcpopt import introspect

    async with connect(messy_target) as client:
        specs = classify(introspect.normalize_all(await client.list_tools()))
        pool = await tier_a_harvest(client, specs, max_calls=25)
        called = {c["tool"] for c in client.call_log}

    assert called <= {"list_widgets", "search_widgets", "get_widget"}
    assert "create_widget" not in called and "delete_widget" not in called
    assert len(pool) > 0


async def test_tier_a_cap_is_a_hard_budget(messy_target: str) -> None:
    from mcpopt import introspect

    async with connect(messy_target) as client:
        specs = classify(introspect.normalize_all(await client.list_tools()))
        await tier_a_harvest(client, specs, max_calls=1)
        assert len(client.call_log) == 1


# --------------------------------------------------------------------------- #
# Tier B
# --------------------------------------------------------------------------- #


def test_seed_file_loads_scalars_and_lists(tmp_path) -> None:
    p = tmp_path / "seed.yaml"
    p.write_text("user_id:\n  - u-1\n  - u-2\nrepo: acme/widgets\n")
    pool = load_seed(str(p))
    assert pool.values["user_id"] == ["u-1", "u-2"]
    assert pool.values["repo"] == ["acme/widgets"]
    assert pool.get("repo")[1] == "B"


# --------------------------------------------------------------------------- #
# Tier C
# --------------------------------------------------------------------------- #


def test_tier_c_coerces_to_the_declared_type() -> None:
    assert tier_c_value(param("limit", type="integer"), "t", scripted(["42"])) == 42
    assert tier_c_value(param("limit", type="integer"), "t", scripted(["lots"])) == 1
    assert tier_c_value(param("name"), "t", scripted(['"alpha"'])) == "alpha"


# --------------------------------------------------------------------------- #
# Resolution order A > B > C
# --------------------------------------------------------------------------- #


def spec_with(*params: ParamSpec) -> ToolSpec:
    return ToolSpec(name="t", params=list(params))


def test_tier_a_wins_over_b_and_c() -> None:
    a, b = ValuePool(), ValuePool()
    a.add("user_id", "real-a", "A")
    b.add("user_id", "seed-b", "B")
    fn = scripted(["invented-c"])
    g = ground_args(spec_with(param("user_id")), {"user_id": "sampled"}, a, b, fn)
    assert g.args["user_id"] == "real-a" and g.tiers["user_id"] == "A"
    assert not fn.calls, "the LLM must not be consulted when a real value exists"


def test_tier_b_wins_when_a_is_empty() -> None:
    b = ValuePool()
    b.add("user_id", "seed-b", "B")
    g = ground_args(spec_with(param("user_id")), {"user_id": "sampled"}, ValuePool(), b)
    assert g.args["user_id"] == "seed-b" and g.tiers["user_id"] == "B"


def test_tier_c_is_the_last_resort_and_is_tagged() -> None:
    g = ground_args(
        spec_with(param("user_id")), {"user_id": "sampled"}, ValuePool(), None, scripted(["c-val"])
    )
    assert g.args["user_id"] == "c-val" and g.tiers["user_id"] == "C"


def test_enums_are_never_replaced() -> None:
    """Substituting a pooled value into an enum would violate the schema."""
    pool = ValuePool()
    pool.add("string:status", "anything", "A")
    spec = spec_with(param("status", enum=["open", "closed"]))
    g = ground_args(spec, {"status": "open"}, pool)
    assert g.args["status"] == "open" and g.tiers["status"] == "A"


def test_task_tier_is_the_worst_argument_tier() -> None:
    """One synthetic argument makes the whole task Tier C, which R4 then flags."""
    a = ValuePool()
    a.add("user_id", "real", "A")
    g = ground_args(
        spec_with(param("user_id"), param("nickname")),
        {"user_id": "x", "nickname": "y"},
        a,
        None,
        scripted(["invented"]),
    )
    assert g.tiers == {"user_id": "A", "nickname": "C"}
    assert g.worst_tier == "C"


def test_grounding_is_seed_reproducible() -> None:
    pool = ValuePool()
    for v in ["u-1", "u-2", "u-3"]:
        pool.add("user_id", v, "A")
    spec = spec_with(param("user_id"))
    first = ground_args(spec, {"user_id": "x"}, pool, rng=random.Random(5)).args
    second = ground_args(spec, {"user_id": "x"}, pool, rng=random.Random(5)).args
    assert first == second
