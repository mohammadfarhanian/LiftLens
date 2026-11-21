"""Synthetic train/dev fixtures. No public-data results used in unit tests."""

import numpy as np
import pandas as pd
import pytest

from liftlens.data import APPROVED_FEATURES, EXCLUDED_FEATURES
from liftlens.train import assert_fitted_feature_contract, fit_candidate, train_dev_only


def fake_frame(n=80):
    return pd.DataFrame({
        "age": [25 + i % 30 for i in range(n)],
        "job": ["admin." if i % 2 else "technician" for i in range(n)],
        "marital": ["single" if i % 2 else "married" for i in range(n)],
        "education": ["primary" if i % 2 else "secondary" for i in range(n)],
        "default": ["yes" if i % 9 == 0 else "no" for i in range(n)],
        "balance": [float(i * 15) for i in range(n)],
        "housing": ["yes" if i % 2 else "no" for i in range(n)],
        "loan": ["no"] * n,
        "pdays": [-1] * n,
        "previous": [i % 3 for i in range(n)],
        "poutcome": ["unknown"] * n,
        "duration": [999 if i % 2 else 0 for i in range(n)],  # intentionally banned
        "campaign": [6] * n,
        "y": ["yes" if i % 2 else "no" for i in range(n)],
    })


def test_select_only_frozen_train_and_dev():
    frame = fake_frame()
    assignments = ["train"] * 48 + ["dev"] * 16 + ["calibration"] * 8 + ["holdout"] * 8
    x_train, y_train, x_dev, y_dev = train_dev_only(frame, assignments)
    assert len(x_train) == 48 and len(x_dev) == 16
    assert tuple(x_train.columns) == tuple(x_dev.columns) == APPROVED_FEATURES
    assert not set(x_train.index).intersection(x_dev.index)
    assert not (set(EXCLUDED_FEATURES) & set(x_train.columns))
    assert int(y_train.sum()) == 24 and int(y_dev.sum()) == 8
    frame.loc[frame.index[-16:], "y"] = "yes"  # only calibration/holdout changed
    _, y_train_same, _, y_dev_same = train_dev_only(frame, assignments)
    np.testing.assert_array_equal(y_train, y_train_same)
    np.testing.assert_array_equal(y_dev, y_dev_same)


@pytest.mark.parametrize("kind", ["logistic", "catboost"])
def test_fitted_models_use_exact_pre_call_fields(kind):
    frame = fake_frame()
    x_train = frame.loc[:, list(APPROVED_FEATURES)]
    y_train = (frame["y"] == "yes").astype(int).to_numpy()
    model = fit_candidate(kind, x_train, y_train)
    names = assert_fitted_feature_contract(model)
    assert len(names) >= len(APPROVED_FEATURES)
    assert len(model.predict_proba(x_train.iloc[:3])[:, 1]) == 3
    assert all(0 <= p <= 1 for p in model.predict_proba(x_train.iloc[:3])[:, 1])


def test_reject_extra_model_inputs_and_invalid_split():
    f = fake_frame()
    with pytest.raises(ValueError, match="explicitly selected"):
        fit_candidate("logistic", f.drop(columns=["y"]), (f.y == "yes").astype(int))
    with pytest.raises(ValueError, match="Unknown frozen partition"):
        train_dev_only(f, ["train"] * 79 + ["other"])
