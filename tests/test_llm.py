from __future__ import annotations

import pytest

from mcpopt.llm import (
    BudgetExceeded,
    BudgetTracker,
    DiskCache,
    cache_key,
    first_text,
    parse_json_response,
    scripted,
)


def test_cache_roundtrip_and_hit_accounting(tmp_path) -> None:
    cache = DiskCache(tmp_path)
    key = cache_key("m", "hello", temperature=0.0)
    assert cache.get(key) is None
    cache.put(key, "world")
    assert cache.get(key) == "world"
    assert (cache.hits, cache.misses) == (1, 1)


def test_cache_key_is_stable_and_sensitive_to_every_input() -> None:
    base = cache_key("m", "p", temperature=0.0)
    assert base == cache_key("m", "p", temperature=0.0)
    assert base != cache_key("m2", "p", temperature=0.0)
    assert base != cache_key("m", "p", temperature=0.9)


def test_budget_is_a_hard_stop_not_a_warning() -> None:
    b = BudgetTracker(limit_usd=1.0)
    b.charge(0.6)
    assert b.remaining() == pytest.approx(0.4)
    with pytest.raises(BudgetExceeded):
        b.charge(0.6)


def test_unlimited_budget_never_raises() -> None:
    b = BudgetTracker()
    b.charge(1e6)
    assert b.remaining() == float("inf")


@pytest.mark.parametrize(
    "raw",
    [
        '{"tool": "x", "args": {}}',
        '```json\n{"tool": "x", "args": {}}\n```',
        'Sure! Here you go:\n{"tool": "x", "args": {}}\nHope that helps.',
        '```\n{"tool": "x", "args": {}}\n```',
    ],
)
def test_parse_json_survives_the_ways_models_wrap_json(raw: str) -> None:
    assert parse_json_response(raw) == {"tool": "x", "args": {}}


def test_parse_json_handles_arrays() -> None:
    assert parse_json_response("here: [1, 2, 3]") == [1, 2, 3]


def test_parse_json_raises_on_prose_only() -> None:
    with pytest.raises(ValueError):
        parse_json_response("I am afraid I cannot do that")


def test_first_text_normalizes_single_and_multi_sample_results() -> None:
    assert first_text("a") == "a"
    assert first_text(["a", "b"]) == "a"


def test_scripted_records_calls_and_runs_dry_when_exhausted() -> None:
    fn = scripted(["one"])
    assert fn("p", model="m") == "one"
    assert fn("p2") == ""
    assert fn.calls[0]["model"] == "m"
