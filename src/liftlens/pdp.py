"""Small descriptive partial-dependence calculation for the *served* scorer.

Age is varied over a predeclared grid on a development-only sample. This is a
model sensitivity view, NOT a counterfactual/causal outcome estimate.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from liftlens.data import APPROVED_FEATURES

AGE_GRID = tuple(range(25, 76, 5))
MAX_SERVING_BATCH = 25


def age_partial_dependence(scorer, development: pd.DataFrame,
                           *, grid=AGE_GRID, batch_size=MAX_SERVING_BATCH) -> list[dict]:
    if tuple(development.columns) != APPROVED_FEATURES or development.empty:
        raise ValueError("PDP input must be nonempty development data with exact approved features")
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or not 1 <= batch_size <= 25:
        raise ValueError("Prediction batch size must be 1..25")
    if not grid or any(not isinstance(age, int) or isinstance(age, bool) or not 18 <= age <= 120 for age in grid):
        raise ValueError("Age grid must contain whole ages from 18 to 120")
    if len(set(grid)) != len(grid) or list(grid) != sorted(grid):
        raise ValueError("Age grid must be strictly increasing without duplicates")
    result = []
    for age in grid:
        altered = development.copy()
        altered.loc[:, "age"] = age
        records = altered.to_dict(orient="records")
        probabilities = []
        for first in range(0, len(records), batch_size):
            probabilities.extend(scorer.predict(records[first:first + batch_size]))
        p = np.asarray(probabilities, dtype=float)
        if len(p) != len(development) or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
            raise ValueError("Served scorer returned an invalid PDP prediction")
        result.append({"age": age, "mean_predicted_probability": float(p.mean())})
    return result
