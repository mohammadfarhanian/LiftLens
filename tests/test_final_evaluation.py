"""Tiny fixture-based holdout guard tests: not a full-UCI benchmark."""

import json
from pathlib import Path

import numpy as np
import pytest

from liftlens.final_evaluation import fixed_capacity, holdout_comparison
from scripts.evaluate import write_once_or_verify


def test_capacity_rounds_up_before_any_test_labels():
    assert fixed_capacity(11, 0.10) == 2
    assert fixed_capacity(10, 0.10) == 1
    assert fixed_capacity(1, 0.10) == 1


@pytest.mark.parametrize("n,fraction", [(0, 0.1), (-3, 0.1), (10, 0), (10, 1.1), (10, float('nan'))])
def test_invalid_policy_inputs_rejected(n, fraction):
    with pytest.raises(ValueError):
        fixed_capacity(n, fraction)


def test_fixed_holdout_comparison_counts_and_random_reproducibility():
    training = np.array([0, 0, 0, 1, 1])
    y = np.array([0, 1, 0, 1, 0, 0, 1, 0, 1, 0])
    saved = np.array([.11, .9, .13, .8, .15, .16, .7, .18, .6, .10])
    logistic = np.full(10, .4)
    one = holdout_comparison(training, y, saved, logistic, fraction=.1)
    two = holdout_comparison(training, y, saved, logistic, fraction=.1)
    assert one == two
    assert one["capacity_k"] == 1
    assert one["metrics"]["locked_saved_model"]["top_k"]["selected_positives"] == 1
    assert one["metrics"]["dummy_train_prevalence"]["brier"] == pytest.approx(.24)
    assert one["train_prevalence_used_for_dummy"] == .4


def test_invalid_holdout_scores_rejected():
    with pytest.raises(ValueError):
        holdout_comparison([0, 1], [0, 1], [float('nan'), .2], [.2, .8], fraction=.1)


def test_holdout_report_is_immutable_on_changed_rerun(tmp_path: Path):
    file = tmp_path / "holdout_metrics.json"
    write_once_or_verify(file, '{"a": 1}\n')
    write_once_or_verify(file, '{"a": 1}\n')
    with pytest.raises(ValueError, match="refusing overwrite"):
        write_once_or_verify(file, '{"a": 2}\n')
    assert json.loads(file.read_text()) == {"a": 1}
