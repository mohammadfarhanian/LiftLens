"""Exact synthetic sanity checks for ranking metric math and edge cases."""

import pytest

from liftlens.evaluate import score_summary, top_k_stats


def test_known_top_k_math():
    got = top_k_stats([1, 0, 1, 0], [.9, .8, .7, .6], k=2)
    assert got["population"] == 4
    assert got["selected_positives"] == 1
    assert got["precision_at_k"] == 0.5
    assert got["lift_at_k"] == 1.0
    assert got["positive_capture_rate"] == 0.5


def test_k_zero_and_greater_than_population():
    small = top_k_stats([1, 0, 1, 0], [.9, .1, .8, .2], k=0)
    assert small["selected_k"] == 0
    assert small["precision_at_k"] is None
    big = top_k_stats([1, 0, 1, 0], [.9, .1, .8, .2], k=20)
    assert (big["requested_k"], big["selected_k"]) == (20, 4)
    assert big["lift_at_k"] == 1.0


def test_zero_positive_and_empty_cohorts_are_explicit():
    no_positive = top_k_stats([0, 0], [.7, .2], k=1)
    assert no_positive["lift_at_k"] is None
    assert no_positive["positive_capture_rate"] is None
    empty = top_k_stats([], [], k=99)
    assert empty["population"] == 0 and empty["selected_k"] == 0
    assert empty["prevalence"] is None
    with pytest.raises(ValueError, match="empty"):
        score_summary([], [], k=0)


def test_stable_ties_deterministic():
    assert top_k_stats([1, 0, 0], [.5, .5, .5], 1)["selected_positives"] == 1


@pytest.mark.parametrize("labels, scores, k", [
    ([1, 0], [.5], 1),
    ([2, 0], [.5, .2], 1),
    ([1], [float('nan')], 1),
    ([1], [1.1], 1),
    ([1], [.5], -1),
    ([1], [.5], 1.5),
])
def test_bad_metrics_inputs_fail(labels, scores, k):
    with pytest.raises(ValueError):
        top_k_stats(labels, scores, k)


def test_no_skill_constant_scores_has_prevalence_average_precision():
    got = score_summary([0, 1, 0, 1], [.5, .5, .5, .5], k=1)
    assert got["average_precision_pr_auc"] == pytest.approx(0.5)
    assert got["roc_auc"] == pytest.approx(0.5)
    assert got["brier"] == pytest.approx(0.25)


def test_single_class_metric_is_unavailable_not_faked():
    got = score_summary([0, 0], [.1, .2], k=1)
    assert got["average_precision_pr_auc"] is None
    assert got["roc_auc"] is None
