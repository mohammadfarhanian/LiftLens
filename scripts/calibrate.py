"""M1 Day 4: assess calibration and lock a pre-holdout decision policy.

Run scripts/train.py first. Model selection uses train/dev/calibration only.
The source audit checks whole-file target counts for integrity, but no holdout
labels or predictions are extracted for model choice, metrics or charts.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import brier_score_loss

from liftlens.calibration import (
    CALIBRATION_BRIER_MIN_IMPROVEMENT, CALIBRATION_SEED, CAPACITY_FRACTIONS,
    calibrated_probabilities, calibration_fit_assessment_indices, capacity_curve,
    choose_calibration, fit_sigmoid_calibrator, reliability_bins,
)
from liftlens.data import APPROVED_FEATURES, TARGET
from liftlens.evaluate import score_summary
from liftlens.preprocessing import select_approved_features
from liftlens.splits import load_frozen_assignments
from liftlens.train import CANDIDATE_SETTINGS, RANDOM_SEED, fit_candidate, train_dev_only
ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports"

ARTIFACT = ROOT / "artifacts" / "propensity_model.joblib"
LOCK = REPORT / "model_selection_lock.json"


def load_dev_choice(source_sha: str, train_size: int, dev_size: int):
    report = json.loads((REPORT / "dev_metrics.json").read_text(encoding="utf-8"))
    if (report["status"] != "DEVELOPMENT_ONLY__NOT_FINAL_HOLDOUT"
            or report["data_source_sha256"] != source_sha
            or report["seed"] != RANDOM_SEED
            or report["approved_features"] != list(APPROVED_FEATURES)
            or report["candidate_settings"] != CANDIDATE_SETTINGS
            or report["train_rows"] != train_size or report["dev_rows"] != dev_size):
        raise ValueError("Development evidence does not match frozen source, model settings or split")
    choice = report["preliminary_choice"]
    if choice not in ("logistic", "catboost"):
        raise ValueError("Unrecognized preliminary model family")
    selected_ap = report["metrics"][choice]["average_precision_pr_auc"]
    other = "logistic" if choice == "catboost" else "catboost"
    other_ap = report["metrics"][other]["average_precision_pr_auc"]
    expected = "catboost" if report["metrics"]["catboost"]["average_precision_pr_auc"] > report["metrics"]["logistic"]["average_precision_pr_auc"] + 1e-6 else "logistic"
    if choice != expected or selected_ap is None or other_ap is None:
        raise ValueError("Development winner was changed without matching metric evidence")
    return report


def write_once_or_verify(path: Path, data: dict):
    content = (json.dumps(data, indent=2, sort_keys=True) + "\n").encode("utf-8")
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"Locked policy changed: refusing overwrite of {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)


def save_capacity_chart(curve: list[dict], path: Path):
    fractions = [entry["capacity_fraction"] * 100 for entry in curve]
    capture = [100 * entry["positive_capture_rate"] if entry["positive_capture_rate"] is not None else 0 for entry in curve]
    fig, ax = plt.subplots(figsize=(7, 4.3))
    ax.plot(fractions, capture, marker="o", label="Model: observed historical capture")
    ax.plot([0, 100], [0, 100], linestyle="--", label="Random expectation")
    ax.set(xlabel="Contact capacity (% of retrospective dev cohort)",
           ylabel="Historical positive subscriptions captured (%)",
           title="LiftLens: development ranking capacity")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def save_reliability_chart(raw_bins, mapped_bins, path: Path):
    fig, ax = plt.subplots(figsize=(7, 4.3))
    ax.plot([0, 1], [0, 1], linestyle="--", label="Perfect calibration")
    for name, bins in (("Raw", raw_bins), ("Sigmoid candidate", mapped_bins)):
        populated = [row for row in bins if row["count"]]
        ax.plot([row["mean_prediction"] for row in populated],
                [row["observed_rate"] for row in populated], marker="o", label=name)
    ax.set(xlabel="Mean predicted subscription probability", ylabel="Observed subscription frequency",
           title="Internal calibration assessment (not final holdout)", xlim=(0, 1), ylim=(0, 1))
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> int:
    try:
        from prepare_data import inspect_pinned_csv
        frame, source_sha = inspect_pinned_csv()
        assignments = load_frozen_assignments(REPORT, source_sha, len(frame))
        a = np.asarray(assignments)
        x_train, y_train, x_dev, y_dev = train_dev_only(frame, assignments)
        cal_ids = np.flatnonzero(a == "calibration")
        if not len(cal_ids):
            raise ValueError("Calibration partition empty")
        x_cal = select_approved_features(frame.iloc[cal_ids])
        y_cal = (frame.iloc[cal_ids][TARGET] == "yes").astype(int).to_numpy()
        split_meta = json.loads((REPORT / "split_manifest.json").read_text(encoding="utf-8"))
        dev_report = load_dev_choice(source_sha, len(y_train), len(y_dev))
        family = dev_report["preliminary_choice"]

        # FIT ONLY on the frozen train partition; no training on dev/calibration/holdout.
        model = fit_candidate(family, x_train, y_train)
        raw_dev = model.predict_proba(x_dev)[:, 1]
        raw_cal = model.predict_proba(x_cal)[:, 1]
        dev_ap = score_summary(y_dev, raw_dev, k=math.ceil(0.1 * len(y_dev)))["average_precision_pr_auc"]
        recorded_ap = dev_report["metrics"][family]["average_precision_pr_auc"]
        if abs(dev_ap - recorded_ap) > 1e-6:
            raise ValueError("Refitted development PR-AUC differs from Day-3 evidence; investigate environment")

        fit_ids, assess_ids = calibration_fit_assessment_indices(y_cal)
        # Candidate fitted ONLY on calibration-fit subset; evaluated on independent assessment subset.
        trial = fit_sigmoid_calibrator(y_cal[fit_ids], raw_cal[fit_ids])
        raw_assess = raw_cal[assess_ids]
        mapped_assess = calibrated_probabilities(trial, raw_assess)
        brier_raw = float(brier_score_loss(y_cal[assess_ids], raw_assess))
        brier_candidate = float(brier_score_loss(y_cal[assess_ids], mapped_assess))
        enable_calibration = choose_calibration(brier_raw, brier_candidate)
        # After assessing the choice, refit final calibrator on ALL calibration records.
        # Assessment charts remain out-of-sample to the TRIAL calibrator, not this refit.
        final_calibrator = fit_sigmoid_calibrator(y_cal, raw_cal) if enable_calibration else None
        selected_dev = calibrated_probabilities(final_calibrator, raw_dev)
        selected_dev_metrics = score_summary(y_dev, selected_dev, k=math.ceil(0.10 * len(y_dev)))
        curve = capacity_curve(y_dev, selected_dev)
        selected_capacity = next(row for row in curve if row["capacity_fraction"] == 0.10)
        raw_bins = reliability_bins(y_cal[assess_ids], raw_assess)
        candidate_bins = reliability_bins(y_cal[assess_ids], mapped_assess)

        model_spec = {
            "family": family,
            "approved_features": list(APPROVED_FEATURES),
            "source_sha256": source_sha,
            "assignment_sha256": split_meta["assignment_csv_sha256"],
            "candidate_settings": CANDIDATE_SETTINGS[family],
            "calibration_method": "logit_sigmoid" if enable_calibration else "none",
            "calibration_seed": CALIBRATION_SEED,
        }
        model_id = hashlib.sha256(json.dumps(model_spec, sort_keys=True).encode()).hexdigest()[:16]
        lock = {
            "status": "LOCKED_BEFORE_FINAL_HOLDOUT__M1_DAY4",
            "model_id": model_id,
            "selected_model_family": family,
            "selected_calibration": "logit_sigmoid" if enable_calibration else "none",
            "calibration_policy": {
                "fit_split": "calibration/internal_60pct",
                "assessment_split": "calibration/internal_40pct",
                "final_refit_split": "full_calibration_if_selected",
                "choice_metric": "assessment_brier_score",
                "minimum_absolute_brier_improvement": CALIBRATION_BRIER_MIN_IMPROVEMENT,
                "chosen_from_independent_assessment": enable_calibration,
            },
            "capacity_policy": {"type": "top_fraction_ranked", "fraction": 0.10,
                                "tie_break": "stable_original_cohort_order",
                                "description": "Capacity is fixed to 10% of scored cohort; no causal uplift claim"},
            "source_csv_sha256": source_sha,
            "frozen_assignment_sha256": split_meta["assignment_csv_sha256"],
            "pre_holdout_test_policy": "Holdout must not inform candidate, calibration or capacity choices",
        }
        # Refuse changed decisions on rerun BEFORE generating any final artifact.
        write_once_or_verify(LOCK, lock)

        ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": model, "calibrator": final_calibrator,
                     "features": list(APPROVED_FEATURES), "model_id": model_id,
                     "policy": lock}, ARTIFACT, compress=3)
        loaded = joblib.load(ARTIFACT)
        reloaded = calibrated_probabilities(loaded["calibrator"],
                                             loaded["model"].predict_proba(x_dev.iloc[:20])[:, 1])
        np.testing.assert_allclose(reloaded, selected_dev[:20], rtol=1e-9, atol=1e-12)

        save_capacity_chart(curve, REPORT / "ranking_curve.png")
        save_reliability_chart(raw_bins, candidate_bins, REPORT / "calibration_reliability.png")
        calibration_report = {
            "status": "INTERNAL_CALIBRATION_ASSESSMENT__NO_FINAL_HOLDOUT",
            "model_id": model_id, "family": family,
            "calibration_rows": len(y_cal), "calibration_positives": int(y_cal.sum()),
            "fit_rows": len(fit_ids), "fit_positives": int(y_cal[fit_ids].sum()),
            "assessment_rows": len(assess_ids), "assessment_positives": int(y_cal[assess_ids].sum()),
            "raw_assessment_brier": brier_raw,
            "candidate_assessment_brier": brier_candidate,
            "calibration_selected": enable_calibration,
            "method": "sigmoid_logit_of_raw_probability",
            "comparison": "Both curves/scores evaluated on internal calibration assessment labels not used to fit trial calibrator; no holdout labels used",
            "raw_assessment_reliability_bins": raw_bins,
            "candidate_assessment_reliability_bins": candidate_bins,
            "final_refit_note": "If selected, final calibrator refitted on full calibration split; internal assessment chart is not an unbiased evaluation of that refitted object.",
        }
        ranking_report = {
            "status": "RETROSPECTIVE_DEVELOPMENT_ONLY",
            "model_id": model_id, "model_family": family,
            "served_probabilities": "calibrated" if enable_calibration else "raw",
            "dev_rows": len(y_dev), "dev_positives": int(y_dev.sum()),
            "selected_dev_metrics": selected_dev_metrics,
            "capacity_curve": curve,
            "fixed_10pct_capacity": selected_capacity,
            "note": "Observed historical subscription ranking; not incremental response or an actual campaign outcome",
        }
        (REPORT / "calibration.json").write_text(json.dumps(calibration_report, indent=2) + "\n", encoding="utf-8")
        (REPORT / "capacity_policy.json").write_text(json.dumps(ranking_report, indent=2) + "\n", encoding="utf-8")
        print(f"Day-4 model: {family}; artifact ID: {model_id}")
        print(f"Calibration assessment: {len(assess_ids):,} rows, {int(y_cal[assess_ids].sum()):,} positives")
        print(f"Assessment Brier raw={brier_raw:.5f}, sigmoid={brier_candidate:.5f}; "
              f"selected: {'sigmoid' if enable_calibration else 'raw'}")
        print(f"Retrospective dev top-{selected_capacity['selected_k']}: "
              f"precision={selected_capacity['precision_at_k']:.3f}, "
              f"lift={selected_capacity['lift_at_k']:.3f}")
        print("Day-4 reports: calibration.json, capacity_policy.json, model_selection_lock.json, "
              "ranking_curve.png, calibration_reliability.png")
        print(f"Saved/reloaded scorer components: {ARTIFACT}")
        return 0
    except (OSError, ValueError, KeyError, TypeError, ImportError, AssertionError, IndexError) as exc:
        print(f"LiftLens Day-4 FAILED: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
