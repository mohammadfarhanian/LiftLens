"""Small data fixtures test unknown categories and train-only fitted state."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from liftlens.data import APPROVED_FEATURES, EXCLUDED_FEATURES
from liftlens.preprocessing import build_preprocessor, select_approved_features


def synthetic_frame() -> pd.DataFrame:
    frame = pd.DataFrame({
        "age": [25, 49, 31], "job": ["student", "admin.", "brand_new_job"],
        "marital": ["single", "married", "single"],
        "education": ["secondary", "primary", "secondary"],
        "default": ["no", "no", "yes"], "balance": [0, 500, 10],
        "housing": ["yes", "no", "yes"], "loan": ["no", "no", "yes"],
        "pdays": [-1, 15, -1], "previous": [0, 2, 0],
        "poutcome": ["unknown", "success", "failure"],
        "duration": [10, 999, 500], "campaign": [1, 20, 2],
    })
    return frame


def test_schema_selection_removes_post_contact_data():
    approved = select_approved_features(synthetic_frame())
    assert tuple(approved.columns) == APPROVED_FEATURES
    assert not set(EXCLUDED_FEATURES) & set(approved.columns)
    with pytest.raises(ValueError, match="missing"):
        select_approved_features(pd.DataFrame({"age": [20]}))


def test_unseen_categorical_value_does_not_get_fitted_on_dev():
    frame = synthetic_frame()
    train = select_approved_features(frame.iloc[:2])
    dev = select_approved_features(frame.iloc[2:])
    preprocessor = build_preprocessor()
    preprocessor.fit(train)
    names_before = preprocessor.get_feature_names_out().tolist()
    result = preprocessor.transform(dev)
    assert result.shape == (1, len(names_before))
    assert preprocessor.get_feature_names_out().tolist() == names_before
    assert not any("brand_new_job" in name for name in names_before)
    assert not any("duration" in name or "campaign" in name for name in names_before)


def test_preprocessor_training_numeric_state_excludes_dev_outlier():
    frame = synthetic_frame()
    frame.loc[2, "balance"] = 1000000
    preprocessor = build_preprocessor()
    preprocessor.fit(select_approved_features(frame.iloc[:2]))
    scaler = preprocessor.named_transformers_["numeric"].named_steps["scale"]
    # Numeric order is age/balance/pdays/previous; mean balance only 0 and 500.
    assert scaler.mean_[1] == pytest.approx(250.0)
