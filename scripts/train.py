"""M1 Day 3: train on FROZEN train only and compare on FROZEN dev only.

No holdout labels/predictions or calibration partition are read for selection.
No checkpoint/model artifact is saved at this stage; Day 4 locks final policy.
"""

from __future__ import annotations

import json
import math
import sys

import numpy as np

from liftlens.data import APPROVED_FEATURES
from liftlens.evaluate import score_summary
from liftlens.splits import load_frozen_assignments
from liftlens.train import CANDIDATE_SETTINGS, RANDOM_SEED, fit_candidate, train_dev_only
from prepare_data import REPORT, inspect_pinned_csv


def main() -> int:
    try:
        frame, source_sha = inspect_pinned_csv()
        assignments = load_frozen_assignments(REPORT, source_sha, len(frame))
        x_train, y_train, x_dev, y_dev = train_dev_only(frame, assignments)

        # Fixed policy is illustrative; do not tune contact capacity using holdout.
        contact_capacity_fraction = 0.10
        capacity = math.ceil(contact_capacity_fraction * len(y_dev))
        random_scores = np.random.default_rng(RANDOM_SEED).uniform(size=len(y_dev))
        metrics = {"random_ranking": score_summary(y_dev, random_scores, k=capacity)}
        model_input_names = {}
        for kind in ("logistic", "catboost"):
            model = fit_candidate(kind, x_train, y_train)
            probabilities = model.predict_proba(x_dev)[:, 1]
            metrics[kind] = score_summary(y_dev, probabilities, k=capacity)
            model_input_names[kind] = list(model.named_steps["preprocess"].feature_names_in_)
            print(f"{kind}: PR-AUC={metrics[kind]['average_precision_pr_auc']:.4f}, "
                  f"AUROC={metrics[kind]['roc_auc']:.4f}, Brier={metrics[kind]['brier']:.4f}, "
                  f"lift@{capacity}={metrics[kind]['top_k']['lift_at_k']:.3f}")

        # Preference for simpler logistic if tied to floating-point tolerance.
        logistic_ap = metrics["logistic"]["average_precision_pr_auc"]
        boosted_ap = metrics["catboost"]["average_precision_pr_auc"]
        chosen = "catboost" if boosted_ap > logistic_ap + 1e-6 else "logistic"
        report = {
            "status": "DEVELOPMENT_ONLY__NOT_FINAL_HOLDOUT",
            "data_source_sha256": source_sha,
            "seed": RANDOM_SEED,
            "train_rows": len(x_train),
            "train_positives": int(y_train.sum()),
            "dev_rows": len(x_dev),
            "dev_positives": int(y_dev.sum()),
            "approved_features": list(APPROVED_FEATURES),
            "trained_raw_feature_names": model_input_names,
            "candidate_settings": CANDIDATE_SETTINGS,
            "capacity_policy": {"fraction": contact_capacity_fraction, "selected_k": capacity,
                                "status": "illustrative_fixed_rule__not_yet_finalized"},
            "metrics": metrics,
            "preliminary_choice": chosen,
            "choice_reason": "Highest dev average precision (PR-AUC); logistic preferred for near-ties. "
                             "Calibration and capacity policy must be assessed and locked on Day 4.",
            "limitations": [
                "Retrospective stratified row split, not temporal or customer-disjoint.",
                "Random-ranking comparator uses independent seeded uniform scores, not a trained model.",
                "Top-k lift is relative to historical prevalence, never causal marketing uplift.",
                "No labels/scores from calibration or final holdout used in model selection.",
                "Raw scores are not calibrated; Day 4 calibration analysis is pending.",
            ],
        }
        REPORT.mkdir(parents=True, exist_ok=True)
        output = REPORT / "dev_metrics.json"
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Preliminary model family: {chosen} (development PR-AUC only)")
        print(f"Day-3 development report: {output}")
        return 0
    except (OSError, ValueError, KeyError, TypeError, ImportError) as exc:
        print(f"LiftLens Day-3 FAILED: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
