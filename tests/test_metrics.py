"""Metrics and statistics. Values here are hand-computed, not snapshot from the code."""

from __future__ import annotations

import math

import pytest

from mcpopt.metrics import (
    TaskOutcome,
    align,
    args_match,
    args_stated_match,
    compute,
    estimate_tokens,
    filter_headline,
    mcnemar,
    normalize_value,
    paired_bootstrap,
    tokens_per_point,
)


def outcome(tid: str, *, correct=True, args_ok=True, difficulty="med", calls=1) -> TaskOutcome:
    return TaskOutcome(
        task_id=tid,
        difficulty=difficulty,
        gt_tool="search",
        first_tool="search" if correct else "list",
        gt_args={"q": "x"},
        emitted_args={"q": "x"} if args_ok else {"q": "y"},
        n_calls=calls,
        made_any_call=True,
    )


# --------------------------------------------------------------------------- #
# Normalization
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("Open", "open"),
        ("  open  ", "open"),
        ("42", 42),
        ("2026-08-09T00:00:00Z", "2026-08-09"),
    ],
)
def test_normalization_treats_cosmetic_differences_as_equal(a, b) -> None:
    assert normalize_value(a) == normalize_value(b)


def test_normalization_does_not_collapse_genuinely_different_values() -> None:
    assert normalize_value("open") != normalize_value("closed")
    assert normalize_value(42) != normalize_value(43)


def test_args_match_is_key_order_independent_but_not_key_set_independent() -> None:
    assert args_match({"a": 1, "b": 2}, {"b": 2, "a": 1})
    assert not args_match({"a": 1}, {"a": 1, "b": 2})
    assert not args_match({"a": 1, "b": 2}, {"a": 1})


def test_args_match_recurses_into_nested_structures() -> None:
    assert args_match({"w": {"tags": ["A", "B"]}}, {"w": {"tags": ["a", "b"]}})


# --------------------------------------------------------------------------- #
# The four metrics
# --------------------------------------------------------------------------- #


def test_metrics_on_a_hand_counted_set() -> None:
    outcomes = [
        outcome("1", correct=True, args_ok=True, calls=1),
        outcome("2", correct=True, args_ok=False, calls=2),
        outcome("3", correct=False, calls=3),
        outcome("4", correct=True, args_ok=True, calls=1),
    ]
    m = compute(outcomes)
    assert m.selection_accuracy == 0.75  # 3 of 4
    assert m.argument_accuracy == 0.5  # 2 of 4
    assert m.calls_to_completion == pytest.approx(1.75)  # (1+2+3+1)/4
    assert m.n == 4


def test_argument_accuracy_is_conditioned_on_the_correct_tool() -> None:
    """Right args under the wrong tool is not a correct call."""
    o = TaskOutcome(
        task_id="x",
        gt_tool="search",
        first_tool="list",
        gt_args={"q": "x"},
        emitted_args={"q": "x"},
    )
    assert o.selection_correct is False
    assert o.args_correct is False


def test_calls_to_completion_is_capped() -> None:
    m = compute([outcome("1", calls=99)])
    assert m.calls_to_completion == 4.0


def test_unnecessary_call_rate_uses_only_distractors() -> None:
    outcomes = [
        outcome("1"),
        TaskOutcome(task_id="d1", gt_tool=None, made_any_call=True),
        TaskOutcome(task_id="d2", gt_tool=None, made_any_call=False),
    ]
    m = compute(outcomes)
    assert m.unnecessary_call_rate == 0.5
    assert m.n == 1 and m.n_distractors == 2


def test_distractors_are_excluded_from_selection_accuracy() -> None:
    m = compute([outcome("1"), TaskOutcome(task_id="d", gt_tool=None, made_any_call=True)])
    assert m.selection_accuracy == 1.0


def test_empty_input_does_not_divide_by_zero() -> None:
    m = compute([])
    assert m.selection_accuracy == 0.0 and m.n == 0


def test_headline_filter_drops_easy_tasks() -> None:
    outcomes = [
        outcome("1", difficulty="easy"),
        outcome("2", difficulty="med"),
        outcome("3", difficulty="hard"),
    ]
    assert [o.task_id for o in filter_headline(outcomes)] == ["2", "3"]


# --------------------------------------------------------------------------- #
# Paired bootstrap
# --------------------------------------------------------------------------- #


def test_identical_conditions_give_zero_delta_and_a_ci_containing_zero() -> None:
    base = [outcome(str(i)) for i in range(20)]
    r = paired_bootstrap(base, list(base), resamples=500, seed=1)
    assert r.mean_delta == 0.0
    assert r.ci_low <= 0 <= r.ci_high
    assert not r.significant


def test_uniform_improvement_is_significant_and_correctly_signed() -> None:
    base = [outcome(str(i), correct=False) for i in range(40)]
    treat = [outcome(str(i), correct=True) for i in range(40)]
    r = paired_bootstrap(base, treat, resamples=1000, seed=1)
    assert r.mean_delta == pytest.approx(100.0)
    assert r.significant


def test_uniform_regression_is_significant_and_negative() -> None:
    base = [outcome(str(i), correct=True) for i in range(40)]
    treat = [outcome(str(i), correct=False) for i in range(40)]
    r = paired_bootstrap(base, treat, resamples=1000, seed=1)
    assert r.mean_delta == pytest.approx(-100.0)
    assert r.significant and r.ci_high < 0


def test_a_one_task_improvement_in_forty_is_not_significant() -> None:
    """The bar has to reject noise, or every ablation looks like a win."""
    base = [outcome(str(i), correct=i > 0) for i in range(40)]
    treat = [outcome(str(i), correct=True) for i in range(40)]
    r = paired_bootstrap(base, treat, resamples=2000, seed=3)
    assert 0 < r.mean_delta < 5
    assert not r.significant


def test_bootstrap_is_seed_reproducible() -> None:
    base = [outcome(str(i), correct=i % 3 != 0) for i in range(30)]
    treat = [outcome(str(i), correct=i % 4 != 0) for i in range(30)]
    a = paired_bootstrap(base, treat, resamples=500, seed=7)
    b = paired_bootstrap(base, treat, resamples=500, seed=7)
    assert (a.ci_low, a.ci_high) == (b.ci_low, b.ci_high)


def test_bootstrap_rejects_unaligned_sequences() -> None:
    with pytest.raises(ValueError):
        paired_bootstrap([outcome("1")], [outcome("1"), outcome("2")])


def test_align_restricts_to_shared_ids_in_stable_order() -> None:
    base = [outcome("b"), outcome("a"), outcome("c")]
    treat = [outcome("a"), outcome("b")]
    b, t = align(base, treat)
    assert [o.task_id for o in b] == ["a", "b"] == [o.task_id for o in t]


def test_bootstrap_accepts_a_custom_statistic() -> None:
    base = [outcome(str(i), args_ok=False) for i in range(20)]
    treat = [outcome(str(i), args_ok=True) for i in range(20)]
    r = paired_bootstrap(
        base, treat, statistic=lambda os_: compute(os_).argument_accuracy, resamples=500, seed=1
    )
    assert r.mean_delta == pytest.approx(100.0)


# --------------------------------------------------------------------------- #
# McNemar
# --------------------------------------------------------------------------- #


def test_mcnemar_counts_discordant_pairs_in_the_right_direction() -> None:
    base = [outcome("1", correct=True), outcome("2", correct=False), outcome("3", correct=True)]
    treat = [outcome("1", correct=False), outcome("2", correct=True), outcome("3", correct=True)]
    r = mcnemar(base, treat)
    assert (r.b, r.c, r.n_discordant) == (1, 1, 2)


def test_mcnemar_p_value_matches_the_exact_binomial_by_hand() -> None:
    """b=0, c=10: two-sided p = 2 * (1/2)^10 = 0.001953125."""
    base = [outcome(str(i), correct=False) for i in range(10)]
    treat = [outcome(str(i), correct=True) for i in range(10)]
    r = mcnemar(base, treat)
    assert (r.b, r.c) == (0, 10)
    assert r.p_value == pytest.approx(2 * 0.5**10)
    assert r.significant


def test_mcnemar_p_value_for_a_mixed_split_by_hand() -> None:
    """b=1, c=5: two-sided p = 2 * (C(6,0)+C(6,1))/2^6 = 2 * 7/64."""
    base = [outcome(str(i), correct=i == 0) for i in range(6)]
    treat = [outcome(str(i), correct=i != 0) for i in range(6)]
    r = mcnemar(base, treat)
    assert (r.b, r.c) == (1, 5)
    assert r.p_value == pytest.approx(2 * (math.comb(6, 0) + math.comb(6, 1)) / 64)
    assert not r.significant


def test_mcnemar_with_no_discordant_pairs_is_p_one() -> None:
    base = [outcome(str(i)) for i in range(10)]
    assert mcnemar(base, list(base)).p_value == 1.0


def test_mcnemar_is_symmetric_in_magnitude() -> None:
    base = [outcome(str(i), correct=False) for i in range(8)]
    treat = [outcome(str(i), correct=True) for i in range(8)]
    assert mcnemar(base, treat).p_value == mcnemar(treat, base).p_value


# --------------------------------------------------------------------------- #
# Length pressure
# --------------------------------------------------------------------------- #


def test_tokens_per_point_quantifies_the_length_tradeoff() -> None:
    assert tokens_per_point(5.0, baseline_tokens=100, optimized_tokens=150) == 10.0


def test_tokens_per_point_is_undefined_without_a_gain() -> None:
    assert tokens_per_point(0.0, 100, 150) is None
    assert tokens_per_point(-2.0, 100, 150) is None


def test_estimate_tokens_is_monotonic_and_zero_for_empty() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens("a" * 40) > estimate_tokens("a" * 4)


# --------------------------------------------------------------------------- #
# Argument-match modes and headline filtering (mirror of the gate's modes)
# --------------------------------------------------------------------------- #


def test_stated_match_allows_exactly_one_omitted_argument() -> None:
    gt = {"path": "/a.txt", "head": 10}
    assert args_stated_match(gt, {"path": "/a.txt"})
    assert args_stated_match(gt, gt)
    assert not args_stated_match(gt, {})  # omitting two is not implicit, it is empty
    assert not args_stated_match(gt, {"path": "/b.txt"})  # a stated arg must match
    assert not args_stated_match(gt, {"path": "/a.txt", "tail": 5})  # no invented keys


def test_implicit_register_tasks_score_args_on_the_stated_subset() -> None:
    o = TaskOutcome(
        task_id="t",
        register_style="terse/one_arg_implicit",
        gt_tool="read_file",
        first_tool="read_file",
        gt_args={"path": "/a.txt", "head": 10},
        emitted_args={"path": "/a.txt"},
    )
    assert o.args_correct


def test_confusion_tasks_are_excluded_from_the_argument_metric() -> None:
    outcomes = [
        outcome("1", correct=True, args_ok=True),
        TaskOutcome(
            task_id="c",
            source="confusion",
            gt_tool="a",
            first_tool="a",
            gt_args={},
            emitted_args={"x": 1},
        ),
    ]
    m = compute(outcomes)
    assert m.argument_accuracy == 1.0  # the confusion task does not dilute it
    assert m.selection_accuracy == 1.0  # but it still counts for selection


def test_headline_filter_never_drops_distractors() -> None:
    outcomes = [
        TaskOutcome(task_id="d", difficulty="easy", gt_tool=None, made_any_call=True),
        TaskOutcome(task_id="e", difficulty="easy", gt_tool="a", first_tool="a"),
        TaskOutcome(task_id="h", difficulty="hard", gt_tool="a", first_tool="a"),
    ]
    kept = filter_headline(outcomes)
    assert [o.task_id for o in kept] == ["d", "h"]
    m = compute(kept)
    assert m.n_distractors == 1
    assert m.unnecessary_call_rate == 1.0
