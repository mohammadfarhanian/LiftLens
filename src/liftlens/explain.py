"""Explanations of the saved LiftLens scorer, on the raw-margin (log-odds) scale.

For CatBoost, SHAP contributions come from the *fitted CatBoost classifier* via
its native ShapValues implementation, after the *saved* sklearn preprocessor.
For logistic regression, the fallback is exact linear log-odds contributions,
not SHAP; both variants satisfy an additive reconstruction check.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
from catboost import Pool
from scipy.special import expit
from sklearn.metrics import brier_score_loss

from liftlens.calibration import calibrated_probabilities
from liftlens.data import APPROVED_FEATURES, EXCLUDED_FEATURES
from liftlens.preprocessing import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from liftlens.train import assert_fitted_feature_contract


# Entirely invented; no real bank customer input in public/local explanation.
FICTIONAL_PROSPECT = {
    "age": 39, "job": "technician", "marital": "married", "education": "secondary",
    "default": "no", "balance": 1400, "housing": "yes", "loan": "no",
    "pdays": -1, "previous": 0, "poutcome": "unknown",
}


def validate_saved_bundle(bundle: Mapping, lock: dict, source_sha: str, assignment_sha: str) -> None:
    """Refuse explanations of a different model, data source, or feature contract."""
    if lock.get("status") != "LOCKED_BEFORE_FINAL_HOLDOUT__M1_DAY4":
        raise ValueError("Model selection not locked before final holdout")
    for field, expected in (
        ("model_id", lock.get("model_id")),
        ("features", list(APPROVED_FEATURES)),
    ):
        if bundle.get(field) != expected:
            raise ValueError(f"Saved model {field} does not match locked decision contract")
    if lock.get("source_csv_sha256") != source_sha or lock.get("frozen_assignment_sha256") != assignment_sha:
        raise ValueError("Source/split checksum does not match model-selection lock")
    policy = bundle.get("policy")
    if not isinstance(policy, dict) or policy != lock:
        raise ValueError("Saved model contains an inconsistent policy lock")
    selected = lock.get("selected_calibration")
    if selected == "none" and bundle.get("calibrator") is not None:
        raise ValueError("Locked raw probability scorer unexpectedly contains a calibrator")
    if selected == "logit_sigmoid" and bundle.get("calibrator") is None:
        raise ValueError("Locked calibrated scorer is missing its calibrator")
    if selected not in ("none", "logit_sigmoid"):
        raise ValueError("Unknown locked calibration choice")
    model = bundle.get("model")
    if model is None:
        raise ValueError("Saved model missing")
    assert_fitted_feature_contract(model)
    cls = model.named_steps["classifier"]
    family = lock.get("selected_model_family")
    if family == "catboost" and not hasattr(cls, "get_feature_importance"):
        raise ValueError("Locked CatBoost model does not provide native ShapValues")
    if family == "logistic" and not hasattr(cls, "coef_"):
        raise ValueError("Locked logistic model does not expose coefficients")
    if family not in ("catboost", "logistic"):
        raise ValueError("Unsupported locked family")


def original_feature_groups(preprocessor) -> dict[str, list[int]]:
    """Map one-hot columns by fitted category lengths, not fragile name parsing."""
    transformed = preprocessor.get_feature_names_out()
    num_indices = list(range(*preprocessor.output_indices_["numeric"].indices(len(transformed))))
    cat_indices = list(range(*preprocessor.output_indices_["categorical"].indices(len(transformed))))
    if len(num_indices) != len(NUMERIC_FEATURES):
        raise ValueError("Unexpected numeric transform width")
    encoder = preprocessor.named_transformers_["categorical"].named_steps["encode"]
    if encoder.drop_idx_ is not None:  # not part of this project's fixed preprocessor
        raise ValueError("Unexpected one-hot category dropping")
    if len(encoder.categories_) != len(CATEGORICAL_FEATURES):
        raise ValueError("Categorical feature contract changed")
    groups = {raw: [index] for raw, index in zip(NUMERIC_FEATURES, num_indices)}
    offset = 0
    for raw, categories in zip(CATEGORICAL_FEATURES, encoder.categories_):
        width = len(categories)
        groups[raw] = cat_indices[offset:offset + width]
        if len(groups[raw]) != width:
            raise ValueError("Unexpected one-hot transform width")
        offset += width
    if offset != len(cat_indices):
        raise ValueError("Unexpected categorical transform width")
    if set(groups) != set(APPROVED_FEATURES) or set(groups) & set(EXCLUDED_FEATURES):
        raise ValueError("Attribution groups include disallowed input fields")
    all_positions = [i for indices in groups.values() for i in indices]
    if sorted(all_positions) != list(range(len(transformed))):
        raise ValueError("Attribution groups do not cover transformed inputs exactly")
    return {name: groups[name] for name in APPROVED_FEATURES}


def explain_raw_margin(bundle: Mapping, x_raw: pd.DataFrame) -> dict:
    """Return grouped log-odds contributions, checked against actual scorer output."""
    if tuple(x_raw.columns) != APPROVED_FEATURES or not len(x_raw):
        raise ValueError("Explanation input must be nonempty and use only canonical approved fields")
    model = bundle["model"]
    preprocess = model.named_steps["preprocess"]
    transformed = preprocess.transform(x_raw)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    transformed = np.asarray(transformed, dtype=float)
    if transformed.ndim != 2 or not np.isfinite(transformed).all():
        raise ValueError("Non-finite transformed explanation input")
    family = bundle["policy"]["selected_model_family"]
    classifier = model.named_steps["classifier"]
    if family == "catboost":
        native = np.asarray(classifier.get_feature_importance(Pool(transformed), type="ShapValues"))
        if native.shape != (len(x_raw), transformed.shape[1] + 1):
            raise ValueError("Unexpected CatBoost SHAP matrix shape")
        individual = native[:, :-1]
        expected_margin = native[:, -1]
        actual_margin = np.asarray(classifier.predict(transformed, prediction_type="RawFormulaVal"), dtype=float).reshape(-1)
        method = "catboost_native_tree_shap"
    elif family == "logistic":
        if classifier.coef_.shape != (1, transformed.shape[1]):
            raise ValueError("Expected binary Logistic Regression coefficients")
        individual = transformed * classifier.coef_[0]
        expected_margin = np.full(len(x_raw), float(classifier.intercept_[0]))
        actual_margin = np.asarray(classifier.decision_function(transformed), dtype=float)
        method = "logistic_linear_contributions_not_shap"
    else:
        raise ValueError("Unsupported explanation family")
    groups = original_feature_groups(preprocess)
    grouped = np.column_stack([individual[:, indices].sum(axis=1) for indices in groups.values()])
    reconstructed = expected_margin + grouped.sum(axis=1)
    if not np.allclose(reconstructed, actual_margin, atol=1e-6, rtol=1e-6):
        raise ValueError("Grouped explanation does not reconstruct model raw margin")
    raw_model_probability = np.asarray(model.predict_proba(x_raw)[:, 1], dtype=float)
    if not np.allclose(expit(actual_margin), raw_model_probability, atol=1e-6, rtol=1e-6):
        raise ValueError("Model probabilities differ from explanation's raw margin")
    served = calibrated_probabilities(bundle["calibrator"], raw_model_probability)
    return {
        "method": method,
        "feature_names": list(groups),
        "contributions": grouped,
        "base_margin": expected_margin,
        "raw_margin": actual_margin,
        "raw_probability": raw_model_probability,
        "served_probability": served,
        "max_reconstruction_error": float(np.abs(reconstructed - actual_margin).max()),
        "transformed_feature_count": transformed.shape[1],
    }


def subgroup_diagnostics(x_dev: pd.DataFrame, y_dev, served_scores) -> list[dict]:
    """Descriptive development-only checks, not fairness or causal certification."""
    y = np.asarray(y_dev, dtype=int)
    p = np.asarray(served_scores, dtype=float)
    if len(x_dev) != len(y) or len(y) != len(p):
        raise ValueError("Subgroup inputs must have matching lengths")
    if not np.isin(y, (0, 1)).all() or not np.isfinite(p).all():
        raise ValueError("Subgroup labels/scores invalid")
    if (p < 0).any() or (p > 1).any():
        raise ValueError("Subgroup probabilities outside [0, 1]")
    results = []
    for name in ("yes", "no"):
        mask = (x_dev["housing"] == name).to_numpy()
        if mask.sum() == 0:
            continue
        results.append({
            "segment": f"housing={name}",
            "rows": int(mask.sum()),
            "positives": int(y[mask].sum()),
            "prevalence": float(y[mask].mean()),
            "average_prediction": float(p[mask].mean()),
            "brier": float(brier_score_loss(y[mask], p[mask])),
        })
    return results
