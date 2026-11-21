"""Two minimal fitted sklearn Pipelines for comparable development-only evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from liftlens.data import APPROVED_FEATURES, EXCLUDED_FEATURES, TARGET
from liftlens.preprocessing import build_preprocessor, select_approved_features

class PipelineCatBoost(CatBoostClassifier, ClassifierMixin, BaseEstimator):
    """Expose sklearn classifier tags missing from CatBoost 1.2.8.

    Required for sklearn >=1.6 Pipeline.predict_proba fitted checks.
    No behavior change to CatBoost fitting or prediction.
    """


RANDOM_SEED = 42
CANDIDATE_SETTINGS = {
    "logistic": {"max_iter": 1200, "solver": "lbfgs", "random_state": RANDOM_SEED},
    "catboost": {"iterations": 250, "depth": 5, "learning_rate": 0.05,
                 "loss_function": "Logloss", "random_seed": RANDOM_SEED,
                 "thread_count": 2, "verbose": False, "allow_writing_files": False},
}


def train_dev_only(frame: pd.DataFrame, assignments: list[str]):
    """Return only train and dev; calibration and holdout remain inaccessible."""
    if len(frame) != len(assignments):
        raise ValueError("Frozen assignment count does not match source rows")
    assignment = np.asarray(assignments)
    if not np.isin(assignment, ["train", "dev", "calibration", "holdout"]).all():
        raise ValueError("Unknown frozen partition")
    train_rows = frame.iloc[np.flatnonzero(assignment == "train")]
    dev_rows = frame.iloc[np.flatnonzero(assignment == "dev")]
    if not len(train_rows) or not len(dev_rows):
        raise ValueError("Train/dev partitions must be nonempty")
    y_train = (train_rows[TARGET] == "yes").astype(int).to_numpy()
    y_dev = (dev_rows[TARGET] == "yes").astype(int).to_numpy()
    if len(set(y_train)) != 2 or len(set(y_dev)) != 2:
        raise ValueError("Train/dev partitions each require both target classes")
    return (select_approved_features(train_rows), y_train,
            select_approved_features(dev_rows), y_dev)


def build_candidate(kind: str) -> Pipeline:
    if kind == "logistic":
        classifier = LogisticRegression(**CANDIDATE_SETTINGS["logistic"])
    elif kind == "catboost":
        classifier = PipelineCatBoost(**CANDIDATE_SETTINGS["catboost"])
    else:
        raise ValueError(f"Unsupported candidate: {kind}")
    return Pipeline([("preprocess", build_preprocessor()), ("classifier", classifier)])


def assert_fitted_feature_contract(fitted: Pipeline) -> list[str]:
    preprocess = fitted.named_steps["preprocess"]
    raw_names = tuple(preprocess.feature_names_in_.tolist())
    if raw_names != APPROVED_FEATURES:
        raise ValueError(f"Trained input schema differs from pre-call approved features: {raw_names}")
    transformed = preprocess.get_feature_names_out().tolist()
    if any(any(name == banned or name.startswith(f"{banned}_") for banned in EXCLUDED_FEATURES)
           for name in raw_names):
        raise ValueError("Forbidden field was fitted")
    if any(any(f"__{banned}" == name or f"__{banned}_" in name for banned in EXCLUDED_FEATURES)
           for name in transformed):
        raise ValueError("Forbidden column reached transformed model inputs")
    return transformed


def fit_candidate(kind: str, x_train: pd.DataFrame, y_train):
    if tuple(x_train.columns) != APPROVED_FEATURES:
        raise ValueError("Must fit on explicitly selected approved columns in canonical order")
    fitted = build_candidate(kind)
    fitted.fit(x_train, y_train)
    assert_fitted_feature_contract(fitted)
    return fitted
