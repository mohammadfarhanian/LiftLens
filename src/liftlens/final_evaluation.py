"""Pure final-holdout evaluation helpers (never choose or fit a final model)."""

from __future__ import annotations

import math

import numpy as np

from liftlens.evaluate import score_summary


HOLDOUT_RANDOM_SEED = 314159


def fixed_capacity(n: int, fraction: float) -> int:
    """A locked fractional contact-capacity policy, not a tuned threshold."""
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        raise ValueError("Evaluation cohort must contain at least one row")
    if not isinstance(fraction, (int, float)) or not np.isfinite(fraction) or not (0 < fraction <= 1):
        raise ValueError("Capacity fraction must be in (0, 1]")
    return math.ceil(n * fraction)


def holdout_comparison(y_train, y_holdout, saved_scores, logistic_scores, *, fraction: float) -> dict:
    """Compare saved-model scores to fixed baselines on one holdout cohort.

    Dummy = train-only prevalence; random ranking = seeded uniform scores;
    logistic = training-only fit supplied by caller. No winner is selected here.
    """
    train = np.asarray(y_train)
    y = np.asarray(y_holdout)
    if train.ndim != 1 or not len(train) or not np.isin(train, (0, 1)).all():
        raise ValueError("Training labels must be nonempty binary 0/1")
    if y.ndim != 1 or not len(y) or not np.isin(y, (0, 1)).all():
        raise ValueError("Holdout labels must be nonempty binary 0/1")
    k = fixed_capacity(len(y), fraction)
    dummy = np.full(len(y), float(train.mean()))
    random = np.random.default_rng(HOLDOUT_RANDOM_SEED).uniform(size=len(y))
    return {
        "capacity_fraction": float(fraction),
        "capacity_k": k,
        "train_prevalence_used_for_dummy": float(train.mean()),
        "metrics": {
            "dummy_train_prevalence": score_summary(y, dummy, k=k),
            "random_ranking_seeded": score_summary(y, random, k=k),
            "logistic_train_only": score_summary(y, logistic_scores, k=k),
            "locked_saved_model": score_summary(y, saved_scores, k=k),
        },
    }
