"""Pure, retrospective probability/ranking metrics; never fits a model.

No top-k calculation here estimates treatment effect or incremental conversion.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def _check_inputs(labels, scores) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(labels)
    p = np.asarray(scores, dtype=float)
    if y.ndim != 1 or p.ndim != 1 or len(y) != len(p):
        raise ValueError("Expected equally sized one-dimensional labels and scores")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Labels must be binary 0/1")
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Scores must be finite probabilities in [0,1]")
    return y.astype(int), p


def top_k_stats(labels, scores, k: int) -> dict:
    """Precision/lift/capture among k highest predictions, with stable ties.

    k=0 selects no one; k>N is capped; empty groups are allowed. A lift
    denominator of zero or an empty selection returns None, not infinity.
    """
    y, p = _check_inputs(labels, scores)
    if not isinstance(k, (int, np.integer)) or isinstance(k, (bool, np.bool_)) or k < 0:
        raise ValueError("k must be a nonnegative integer")
    n = len(y)
    selected_count = min(k, n)
    positives = int(y.sum())
    selected = int(y[np.argsort(-p, kind="stable")[:selected_count]].sum())
    prevalence = (positives / n) if n else None
    precision = (selected / selected_count) if selected_count else None
    return {
        "population": n,
        "positives": positives,
        "prevalence": prevalence,
        "requested_k": int(k),
        "selected_k": int(selected_count),
        "selected_positives": selected,
        "precision_at_k": precision,
        "lift_at_k": (precision / prevalence) if precision is not None and prevalence else None,
        "positive_capture_rate": (selected / positives) if positives else None,
    }


def score_summary(labels, scores, *, k: int) -> dict:
    """Dev/holdout metrics with single-class metrics explicitly unavailable."""
    y, p = _check_inputs(labels, scores)
    if not len(y):
        raise ValueError("Cannot compute model quality on an empty evaluation cohort")
    two_classes = len(np.unique(y)) == 2
    return {
        "n_rows": len(y),
        "n_positives": int(y.sum()),
        "prevalence": float(y.mean()),
        "average_precision_pr_auc": float(average_precision_score(y, p)) if two_classes else None,
        "roc_auc": float(roc_auc_score(y, p)) if two_classes else None,
        "brier": float(brier_score_loss(y, p)),
        "top_k": top_k_stats(y, p, k),
    }
