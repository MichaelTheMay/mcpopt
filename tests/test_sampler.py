from __future__ import annotations

import re

from jsonschema import Draft7Validator

from mcpopt.models import ToolSpec
from mcpopt.sampler import sample, sample_calls


def test_every_sample_validates_against_its_own_schema(messy_specs: list[ToolSpec]) -> None:
    """The headline invariant: 100 samples per tool, 100% schema-valid (plan §2, week 2)."""
    for spec in messy_specs:
        validator = Draft7Validator(spec.raw_schema)
        for args in sample(spec, n=100, seed=7):
            assert validator.is_valid(args), f"{spec.name} produced invalid args: {args}"


def test_required_params_always_present(messy_specs: list[ToolSpec]) -> None:
    create = next(s for s in messy_specs if s.name == "create_widget")
    for args in sample(create, n=25, seed=1):
        assert "widget" in args
        assert "name" in args["widget"]
        assert "owner_email" in args["widget"]["meta"] if "meta" in args["widget"] else True


def test_optional_params_are_sometimes_included_and_sometimes_not(
    messy_specs: list[ToolSpec],
) -> None:
    search = next(s for s in messy_specs if s.name == "search_widgets")
    seen = [set(a) for a in sample(search, n=50, seed=3)]
    assert any("status" in s for s in seen)
    assert any("status" not in s for s in seen)


def test_enum_values_come_only_from_the_enum(messy_specs: list[ToolSpec]) -> None:
    search = next(s for s in messy_specs if s.name == "search_widgets")
    for args in sample(search, n=50, seed=5):
        if "status" in args:
            assert args["status"] in {"open", "closed", "archived"}


def test_formats_are_respected(messy_specs: list[ToolSpec]) -> None:
    search = next(s for s in messy_specs if s.name == "search_widgets")
    dates = [a["since"] for a in sample(search, n=50, seed=11) if "since" in a]
    assert dates and all(re.fullmatch(r"\d{4}-\d{2}-\d{2}", d) for d in dates)

    create = next(s for s in messy_specs if s.name == "create_widget")
    emails = [
        a["widget"]["meta"]["owner_email"]
        for a in sample(create, n=50, seed=13)
        if "meta" in a["widget"]
    ]
    assert emails and all("@" in e for e in emails)


def test_numeric_bounds_are_respected(messy_specs: list[ToolSpec]) -> None:
    listing = messy_specs[0]
    limits = [a["limit"] for a in sample(listing, n=50, seed=2) if "limit" in a]
    assert limits and all(1 <= v <= 100 for v in limits)


def test_param_name_semantics_shape_unformatted_strings() -> None:
    spec = ToolSpec.model_validate(
        {
            "name": "read_file",
            "raw_schema": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "user_id": {"type": "string"}},
                "required": ["path", "user_id"],
            },
            "params": [
                {"name": "path", "type": "string", "required": True},
                {"name": "user_id", "type": "string", "required": True},
            ],
        }
    )
    args = sample(spec, n=1, seed=1)[0]
    assert args["path"].startswith("/")
    assert "-" in args["user_id"]


def test_arrays_of_objects_recurse(messy_specs: list[ToolSpec]) -> None:
    create = next(s for s in messy_specs if s.name == "create_widget")
    tagged = [a for a in sample(create, n=50, seed=17) if "tags" in a]
    assert tagged
    for a in tagged:
        assert all("key" in t for t in a["tags"])


def test_same_seed_gives_identical_samples(messy_specs: list[ToolSpec]) -> None:
    assert sample(messy_specs[1], n=20, seed=42) == sample(messy_specs[1], n=20, seed=42)


def test_different_seeds_diverge(messy_specs: list[ToolSpec]) -> None:
    assert sample(messy_specs[1], n=20, seed=42) != sample(messy_specs[1], n=20, seed=43)


def test_sample_calls_spans_every_tool(messy_specs: list[ToolSpec]) -> None:
    calls = sample_calls(messy_specs, n_per_tool=5, seed=1)
    assert len(calls) == 5 * len(messy_specs)
    assert {name for name, _ in calls} == {s.name for s in messy_specs}


def test_tools_with_no_params_yield_empty_args() -> None:
    spec = ToolSpec(name="ping", raw_schema={"type": "object", "properties": {}})
    assert sample(spec, n=3, seed=1) == [{}, {}, {}]
