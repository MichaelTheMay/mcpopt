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


# --------------------------------------------------------------------------- #
# Multi-sample draws
# --------------------------------------------------------------------------- #


def test_cache_key_distinguishes_repeated_draws_of_one_prompt() -> None:
    """Without this the k round-trip samples all hit one cache entry and entropy is 0."""
    keys = {cache_key("m", "p", sample=i, temperature=0.8) for i in range(5)}
    assert len(keys) == 5


def test_multi_sample_draws_are_independent_calls(tmp_path, monkeypatch) -> None:
    """A provider that ignores n would otherwise collapse every task to entropy 0."""
    from mcpopt.llm import DiskCache, litellm_completion

    calls = []

    class FakeChoice:
        def __init__(self, text):
            self.message = type("M", (), {"content": text})()

    class FakeResp:
        def __init__(self, text):
            self.choices = [FakeChoice(text)]  # one choice, as a provider ignoring n would return

    def fake_completion(**kwargs):
        calls.append(kwargs)
        return FakeResp(f"answer {len(calls)}")

    import sys
    import types

    fake_litellm = types.ModuleType("litellm")
    fake_litellm.completion = fake_completion
    fake_litellm.completion_cost = lambda **_: 0.0
    monkeypatch.setitem(sys.modules, "litellm", fake_litellm)

    fn = litellm_completion(cache=DiskCache(tmp_path), default_model="fake/model")
    out = fn("prompt", temperature=0.8, n=5)

    assert isinstance(out, list) and len(out) == 5
    assert len(set(out)) == 5, "samples must differ; identical draws mean entropy is always 0"
    assert len(calls) == 5
    assert all("n" not in c for c in calls), "n is not forwarded; we draw separately"


def test_a_single_sample_returns_a_string_not_a_list(tmp_path, monkeypatch) -> None:
    from mcpopt.llm import DiskCache, litellm_completion

    class FakeResp:
        choices = [type("C", (), {"message": type("M", (), {"content": "one"})()})()]

    import sys
    import types

    fake_litellm = types.ModuleType("litellm")
    fake_litellm.completion = lambda **_: FakeResp()
    fake_litellm.completion_cost = lambda **_: 0.0
    monkeypatch.setitem(sys.modules, "litellm", fake_litellm)

    fn = litellm_completion(cache=DiskCache(tmp_path), default_model="fake/model")
    assert fn("prompt") == "one"
