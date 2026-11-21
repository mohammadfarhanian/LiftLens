"""M1 Day 4: retrospective capacity summaries and sigmoid probability calibration.

All functions operate on supplied labels/scores. No data loading or model training
is hidden here. A calibration diagnostic must use scores on labels that were not
used to fit that calibrator; the command enforces that separation.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from liftlens.evaluate import _check_inputs, top_k_stats

CALIBRATION_SEED = 43
CAPACITY_FRACTIONS = (0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 1.0)
CALIBRATION_BRIER_MIN_IMPROVEMENT = 0.0002


def calibration_fit_assessment_indices(labels, *, seed: int = CALIBRATION_SEED):
    """Separate 60% fit / 40% untouched assessment, within calibration split.

    Both classes are required in both subsets; no dev or final holdout involved.
    """
    y = np.asarray(labels)
    if y.ndim != 1 or len(y) < 20 or not np.isin(y, [0, 1]).all():
        raise ValueError("Calibration partition needs >=20 binary labels")
    counts = np.bincount(y.astype(int), minlength=2)
    if min(counts) < 5:
        raise ValueError("Calibration partition needs >=5 examples of each class")
    all_ids = np.arange(len(y))
    fit, assess = train_test_split(all_ids, train_size=0.60, stratify=y, random_state=seed)
    if not set(fit).isdisjoint(set(assess)) or len(fit) + len(assess) != len(y):
        raise AssertionError("Internal calibration fit/assessment overlap")
    return np.sort(fit), np.sort(assess)


def _logit_features(scores) -> np.ndarray:
    p = np.asarray(scores, dtype=float)
    if p.ndim != 1 or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Calibration requires finite 1D probabilities in [0,1]")
    # Finite extreme logits even for classifiers returning exactly 0 or 1.
    return logit(np.clip(p, 1e-6, 1 - 1e-6)).reshape(-1, 1)


def fit_sigmoid_calibrator(labels, raw_scores):
    """Platt-style logistic map on raw probability *log odds* (not raw features)."""
    y, p = _check_inputs(labels, raw_scores)
    if len(y) < 2 or len(set(y)) != 2:
        raise ValueError("Sigmoid calibration needs both classes")
    # Avoid unstable unconstrained slopes in small or separable subsets.
    calibrator = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
    calibrator.fit(_logit_features(p), y)
    return calibrator


def calibrated_probabilities(calibrator, raw_scores) -> np.ndarray:
    """The saved calibrator is optional: None means raw scores are served."""
    features = _logit_features(raw_scores)
    if calibrator is None:
        return np.asarray(raw_scores, dtype=float).copy()
    return calibrator.predict_proba(features)[:, 1]


def reliability_bins(labels, scores, *, n_bins: int = 10) -> list[dict]:
    """Equal-width probability bins; empty bins carry null values, not 0%."""
    y, p = _check_inputs(labels, scores)
    if not isinstance(n_bins, int) or isinstance(n_bins, bool) or not 2 <= n_bins <= 50:
        raise ValueError("n_bins must be an integer between 2 and 50")
    bin_ids = np.minimum((p * n_bins).astype(int), n_bins - 1)
    out = []
    for index in range(n_bins):
        keep = bin_ids == index
        count = int(keep.sum())
        out.append({
            "bin": index,
            "lower": index / n_bins,
            "upper": (index + 1) / n_bins,
            "count": count,
            "mean_prediction": float(p[keep].mean()) if count else None,
            "observed_rate": float(y[keep].mean()) if count else None,
        })
    return out


def capacity_curve(labels, scores, *, fractions=CAPACITY_FRACTIONS) -> list[dict]:
    """Retrospective ranking concentration for fixed contact-capacity fractions."""
    y, p = _check_inputs(labels, scores)
    if not len(y):
        raise ValueError("Capacity curve requires at least one row")
    out = []
    for fraction in fractions:
        if not isinstance(fraction, (float, int)) or not np.isfinite(fraction) or not 0 <= fraction <= 1:
            raise ValueError("Capacity fractions must fall in [0,1]")
        k = math.ceil(float(fraction) * len(y))
        out.append({"capacity_fraction": float(fraction), **top_k_stats(y, p, k)})
    return out


def choose_calibration(raw_brier: float, calibrated_brier: float) -> bool:
    """Conservative pre-declared Brier selection; tie goes to raw model."""
    if not (math.isfinite(raw_brier) and math.isfinite(calibrated_brier)):
        raise ValueError("Brier scores must be finite")
    return raw_brier - calibrated_brier > CALIBRATION_BRIER_MIN_IMPROVEMENT
