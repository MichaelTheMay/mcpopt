"""Golden tests for schema normalization (plan §2.1). Any MCP SDK upgrade must pass these."""

from __future__ import annotations

from mcpopt import introspect
from mcpopt.models import ToolSpec


def _param(spec: ToolSpec, name: str):
    return next(p for p in spec.params if p.name == name)


def test_normalizes_every_fixture_tool(messy_specs: list[ToolSpec]) -> None:
    assert [s.name for s in messy_specs] == [
        "list_widgets",
        "search_widgets",
        "get_widget",
        "create_widget",
        "delete_widget",
    ]


def test_missing_description_becomes_empty_string_not_none(messy_specs: list[ToolSpec]) -> None:
    listing = messy_specs[0]
    assert listing.description == ""
    assert all(p.description == "" for p in listing.params)


def test_required_flags_and_enums(messy_specs: list[ToolSpec]) -> None:
    search = messy_specs[1]
    assert _param(search, "query").required is True
    assert _param(search, "status").required is False
    assert _param(search, "status").enum == ["open", "closed", "archived"]
    assert _param(search, "since").format == "date"


def test_anyof_union_collapses_and_tags_branches(messy_specs: list[ToolSpec]) -> None:
    get = messy_specs[2]
    ident = _param(get, "id")
    assert ident.type in ("string", "integer")
    assert ident.union_types == ["integer", "string"]
    assert ident.required is True


def test_nullable_list_type_drops_null(messy_specs: list[ToolSpec]) -> None:
    owner = _param(messy_specs[2], "owner")
    assert owner.type == "string"
    assert owner.union_types == ["null", "string"]


def test_oneof_enum_branches_merge(messy_specs: list[ToolSpec]) -> None:
    mode = _param(messy_specs[2], "mode")
    assert sorted(mode.enum or []) == ["full", "summary"]


def test_deep_nesting_recurses_with_required_propagation(messy_specs: list[ToolSpec]) -> None:
    create = messy_specs[3]
    widget = _param(create, "widget")
    assert widget.type == "object" and widget.required is True
    meta = next(c for c in widget.children if c.name == "meta")
    email = next(c for c in meta.children if c.name == "owner_email")
    assert email.format == "email" and email.required is True
    homepage = next(c for c in meta.children if c.name == "homepage")
    assert homepage.format == "uri" and homepage.required is False


def test_array_of_objects_recurses_into_items(messy_specs: list[ToolSpec]) -> None:
    tags = _param(messy_specs[3], "tags")
    assert tags.type == "array"
    item = tags.children[0]
    assert item.name == "[items]"
    assert {c.name for c in item.children} == {"key", "value"}


def test_normalize_tolerates_missing_input_schema() -> None:
    spec = introspect.normalize({"name": "bare"})
    assert spec.params == [] and spec.description == ""


def test_normalize_accepts_snake_case_input_schema_key() -> None:
    spec = introspect.normalize(
        {"name": "t", "input_schema": {"type": "object", "properties": {"x": {"type": "string"}}}}
    )
    assert spec.param_names() == ["x"]
