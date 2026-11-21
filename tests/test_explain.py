"""Unit tests with invented examples. No full UCI metrics are claimed here."""

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from liftlens.data import APPROVED_FEATURES, EXCLUDED_FEATURES
from liftlens.explain import (
    FICTIONAL_PROSPECT, explain_raw_margin, original_feature_groups,
    subgroup_diagnostics, validate_saved_bundle,
)
from liftlens.train import fit_candidate


def synthetic_training(n=80):
    df = pd.DataFrame([{
        **FICTIONAL_PROSPECT,
        "age": 20 + i % 40,
        "balance": i * 42 - 500,
        "job": "admin." if i % 3 else "technician",
        "housing": "yes" if i % 2 else "no",
        "loan": "yes" if i % 5 == 0 else "no",
        "education": "secondary" if i % 3 else "tertiary",
        "poutcome": "unknown" if i % 7 else "success",
        "previous": i % 4,
        "duration": 100000,  # deliberately excluded from model and explanation
    } for i in range(n)])
    x = df.loc[:, list(APPROVED_FEATURES)]
    y = np.asarray([int(i % 3 == 0 or i % 7 == 0) for i in range(n)])
    return x, y


def fitted_bundle(family):
    x, y = synthetic_training()
    model = fit_candidate(family, x, y)
    return x, y, {
        "model": model,
        "calibrator": None,
        "features": list(APPROVED_FEATURES),
        "model_id": "fixture-model",
        "policy": {
            "status": "LOCKED_BEFORE_FINAL_HOLDOUT__M1_DAY4",
            "model_id": "fixture-model", "selected_model_family": family,
            "selected_calibration": "none",
            "source_csv_sha256": "fixture-source",
            "frozen_assignment_sha256": "fixture-split",
        },
    }


@pytest.mark.parametrize("family", ["catboost", "logistic"])
def test_same_fitted_model_explanation_is_additive(family):
    x, _, bundle = fitted_bundle(family)
    result = explain_raw_margin(bundle, x.iloc[:7])
    assert result["contributions"].shape == (7, len(APPROVED_FEATURES))
    assert result["feature_names"] == list(APPROVED_FEATURES)
    assert set(result["feature_names"]).isdisjoint(EXCLUDED_FEATURES)
    assert result["max_reconstruction_error"] < 1e-6
    np.testing.assert_allclose(result["served_probability"], bundle["model"].predict_proba(x.iloc[:7])[:, 1])
    if family == "catboost":
        assert result["method"] == "catboost_native_tree_shap"
    else:
        assert result["method"] == "logistic_linear_contributions_not_shap"


def test_categorical_grouping_covers_all_preprocessed_columns():
    x, _, bundle = fitted_bundle("logistic")
    pre = bundle["model"].named_steps["preprocess"]
    groups = original_feature_groups(pre)
    indices = [i for group in groups.values() for i in group]
    assert sorted(indices) == list(range(len(pre.get_feature_names_out())))
    assert len(groups) == 11
    assert len(x) > 0


def test_reject_tampered_model_lock_and_calibrator():
    _, _, bundle = fitted_bundle("logistic")
    lock = bundle["policy"]
    validate_saved_bundle(bundle, lock, "fixture-source", "fixture-split")
    tampered = deepcopy(bundle)
    tampered["model_id"] = "different"
    with pytest.raises(ValueError, match="model_id"):
        validate_saved_bundle(tampered, lock, "fixture-source", "fixture-split")
    with pytest.raises(ValueError, match="checksum"):
        validate_saved_bundle(bundle, lock, "other-source", "fixture-split")
    tampered_cal = deepcopy(bundle)
    tampered_cal["calibrator"] = object()
    with pytest.raises(ValueError, match="calibrator"):
        validate_saved_bundle(tampered_cal, lock, "fixture-source", "fixture-split")


def test_reject_disallowed_or_unordered_explanation_features():
    x, _, bundle = fitted_bundle("logistic")
    with pytest.raises(ValueError, match="approved fields"):
        explain_raw_margin(bundle, x.assign(duration=42).iloc[:1])
    with pytest.raises(ValueError, match="approved fields"):
        explain_raw_margin(bundle, x[list(reversed(APPROVED_FEATURES))].iloc[:1])


def test_development_subgroup_counts_sum_to_cohort():
    x, y, bundle = fitted_bundle("logistic")
    p = bundle["model"].predict_proba(x)[:, 1]
    groups = subgroup_diagnostics(x, y, p)
    assert len(groups) == 2
    assert sum(row["rows"] for row in groups) == len(x)
    assert sum(row["positives"] for row in groups) == int(y.sum())
    assert all(0 <= row["brier"] <= 1 for row in groups)
