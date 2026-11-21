"""One deliberately small, unfitted sklearn preprocessor for approved columns.

Training will put this in a Pipeline. This module never fits preprocessing on
all rows, does not use any target, and does not persist fitted state.
"""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from liftlens.data import APPROVED_FEATURES

NUMERIC_FEATURES = ("age", "balance", "pdays", "previous")
CATEGORICAL_FEATURES = tuple(f for f in APPROVED_FEATURES if f not in NUMERIC_FEATURES)


def select_approved_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Explicitly choose pre-call fields; a raw CSV may contain excluded fields."""
    missing = [name for name in APPROVED_FEATURES if name not in frame.columns]
    if missing:
        raise ValueError(f"Required pre-contact features missing: {missing}")
    return frame.loc[:, list(APPROVED_FEATURES)].copy()


def build_preprocessor() -> ColumnTransformer:
    numerical = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer(
        [("numeric", numerical, list(NUMERIC_FEATURES)),
         ("categorical", categorical, list(CATEGORICAL_FEATURES))],
        remainder="drop",
        verbose_feature_names_out=True,
    )
