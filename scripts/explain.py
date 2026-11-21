"""M2 Day 5: explain the saved selected scorer, without accessing holdout labels.

Reads the locked Day-4 saved model. Uses only development X/y for aggregate
analytics, plus a fully fictional single prospect for local explanation.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from liftlens.data import APPROVED_FEATURES, SOURCE_PAGE
from liftlens.explain import (
    FICTIONAL_PROSPECT, explain_raw_margin, subgroup_diagnostics,
    validate_saved_bundle,
)
from liftlens.splits import load_frozen_assignments
from liftlens.train import train_dev_only
from prepare_data import inspect_pinned_csv

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports"
DOCS = ROOT / "docs"
ARTIFACT = ROOT / "artifacts" / "propensity_model.joblib"
GLOBAL_SAMPLE_SIZE = 160
GLOBAL_SEED = 71


def plot_global(names: list[str], values: list[float], output: Path, method: str):
    order = np.argsort(values)
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.barh(np.asarray(names)[order], np.asarray(values)[order])
    ax.set(xlabel="Mean absolute contribution to raw log-odds",
           title="LiftLens: grouped development feature importance")
    ax.text(0.99, 0.01, "Model explanation, not causal effect", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(output, dpi=135)
    plt.close(fig)


def plot_local(names: list[str], contributions: list[float], output: Path):
    order = np.argsort(np.abs(contributions))
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.barh(np.asarray(names)[order], np.asarray(contributions)[order])
    ax.axvline(0, linewidth=0.8)
    ax.set(xlabel="Contribution to model raw log-odds (signed)",
           title="LiftLens: fictional prospect, local explanation")
    ax.text(0.99, 0.01, "Associations, not effects of changing a feature",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(output, dpi=135)
    plt.close(fig)


def model_card_text(lock: dict, split_report: dict, dev: dict, cal: dict,
                    explanation: dict) -> str:
    family = lock["selected_model_family"]
    metrics = dev["metrics"][family]
    baseline = dev["metrics"]["logistic"]
    capacity = explanation["dev_top_10_percent"]
    sample = explanation["global_sample_rows"]
    subgroup = explanation["subgroup_diagnostics"]
    groups = "\n".join(
        f"| {row['segment']} | {row['rows']} | {row['positives']} | {row['prevalence']:.3f} | {row['brier']:.4f} |"
        for row in subgroup
    )
    method = explanation["method"]
    return f"""# LiftLens model card — development-stage draft

**Status:** Engineering in progress; **not** independently validated, deployed, or portfolio-approved. **Final holdout: NOT EVALUATED.**

## Intended decision and explicit non-uses

The scorer estimates **historical term-deposit subscription propensity** for a prospective customer *immediately before a marketing call*. At a fixed 10% contact capacity, it can rank a retrospective labelled cohort. It **does not** estimate causal uplift from contact, expected ROI, fairness compliance, loan eligibility, churn, or a guaranteed future response rate. It is not a deployed marketing system.

## Data and provenance

- Source: [UCI Bank Marketing, older full `bank-full.csv` variant]({SOURCE_PAGE}). Dataset use requires source attribution and CC BY 4.0 license review before publication.
- Raw CSV SHA-256: `{lock['source_csv_sha256']}`.
- Frozen split-membership SHA-256: `{lock['frozen_assignment_sha256']}`.
- Partition: stratified random row split (train {split_report['counts']['train']['rows']:,}, development {split_report['counts']['dev']['rows']:,}, calibration {split_report['counts']['calibration']['rows']:,}, untouched final holdout {split_report['counts']['holdout']['rows']:,}).
- No verified timestamps/customer IDs: row-random retrospective scores may be optimistic for future outreach, and individual customers may recur across partitions.

## Features and leakage boundary

Allowed pre-contact inputs ({len(APPROVED_FEATURES)}): {', '.join(f'`{f}`' for f in APPROVED_FEATURES)}.
Excluded current-contact/post-contact features: `contact`, `day`, `month`, `duration`, `campaign`. `duration` is a direct leakage risk. Historical fields (`pdays`, `previous`, `poutcome`) are allowed only if available in a real CRM *before* outreach. The model must never accept unknown extra keys.

## Model and development evidence (NOT final performance)

- Selected family: **{family}**; model ID `{lock['model_id']}`; locked before holdout.
- Calibration choice: **{lock['selected_calibration']}**; raw calibration-assessment Brier **{cal['raw_assessment_brier']:.5f}** vs trial sigmoid **{cal['candidate_assessment_brier']:.5f}**. A tiny apparent improvement did not meet the predeclared threshold; do not call probabilities fully calibrated.
- Selected development PR-AUC **{metrics['average_precision_pr_auc']:.4f}**, AUROC **{metrics['roc_auc']:.4f}**, Brier **{metrics['brier']:.4f}**. Logistic baseline development PR-AUC **{baseline['average_precision_pr_auc']:.4f}**. Positive prevalence **{dev['dev_positives']/dev['dev_rows']:.2%}**, n={dev['dev_rows']:,}.
- Locked top-10% development capacity: k={capacity['selected_k']:,}, precision **{capacity['precision_at_k']:.3f}**, lift **{capacity['lift_at_k']:.3f}** relative to historical prevalence. Lift means *concentration of historical subscribers*, not incremental gain from an intervention.
- Holdout metrics remain pending for Day 7; no claims about unseen future customers or real operational impact.

## Explanation contract

- Method: `{method}`, derived from **the saved model and fitted preprocessing**. One-hot category contributions are summed into the 11 raw fields.
- Global plot: average absolute contribution on **{sample}** randomly sampled development records, independent of their labels. Local plot: a **fully invented** prospect, not a customer example.
- Additive contributions reconstruct the model's **raw log-odds**, not probability percentage-point differences. These associations are not causal explanations. If calibration were used, the probability mapping would be downstream of the raw-margin explanation.

## Descriptive development slices (not fairness certification)

| Segment | Rows | Positives | Observed rate | Brier |
|---|---:|---:|---:|---:|
{groups}

Subgroup differences may reflect dataset and selection bias. Sample sizes and missing segments matter; do not interpret these checks as a validated fairness assessment.

## Limitations and intended validation

Historical selection of whom the bank called makes counterfactual contact gains unidentifiable. Pre-call feature freshness, label quality, subgroup stability and domain shift are unverified. Publishing needs a genuine held-out evaluation, functioning validated API and Streamlit demo, genuine screenshots, source-rights review, owner sign-off and independent reproducibility. Local model artifacts contain executable Python serialization; only load artifacts generated and trusted locally.
"""


def main() -> int:
    try:
        frame, source_sha = inspect_pinned_csv()
        assignments = load_frozen_assignments(REPORT, source_sha, len(frame))
        split_report = json.loads((REPORT / "split_manifest.json").read_text(encoding="utf-8"))
        lock = json.loads((REPORT / "model_selection_lock.json").read_text(encoding="utf-8"))
        bundle = joblib.load(ARTIFACT)  # trusted local output of scripts/calibrate.py only
        validate_saved_bundle(bundle, lock, source_sha, split_report["assignment_csv_sha256"])
        # Strictly skip final holdout and calibration partitions: only train/dev extracted.
        _, _, x_dev, y_dev = train_dev_only(frame, assignments)
        dev_metrics = json.loads((REPORT / "dev_metrics.json").read_text(encoding="utf-8"))
        calibration = json.loads((REPORT / "calibration.json").read_text(encoding="utf-8"))
        ranking = json.loads((REPORT / "capacity_policy.json").read_text(encoding="utf-8"))
        if (dev_metrics["data_source_sha256"] != source_sha or
                dev_metrics["preliminary_choice"] != lock["selected_model_family"] or
                ranking["model_id"] != lock["model_id"] or
                calibration["model_id"] != lock["model_id"]):
            raise ValueError("Development/calibration/capacity evidence does not match locked model")

        rng = np.random.default_rng(GLOBAL_SEED)
        sampled = np.sort(rng.choice(len(x_dev), size=min(len(x_dev), GLOBAL_SAMPLE_SIZE), replace=False))
        global_explanations = explain_raw_margin(bundle, x_dev.iloc[sampled])
        x_fictional = pd.DataFrame([FICTIONAL_PROSPECT]).loc[:, list(APPROVED_FEATURES)]
        local_explanations = explain_raw_margin(bundle, x_fictional)
        if global_explanations["feature_names"] != local_explanations["feature_names"]:
            raise ValueError("Global/local feature contracts disagree")
        names = global_explanations["feature_names"]
        importance = np.mean(np.abs(global_explanations["contributions"]), axis=0)
        local_contributions = local_explanations["contributions"][0]
        all_dev_scores = bundle["model"].predict_proba(x_dev)[:, 1]
        from liftlens.calibration import calibrated_probabilities
        served_dev_scores = calibrated_probabilities(bundle["calibrator"], all_dev_scores)
        subgroups = subgroup_diagnostics(x_dev, y_dev, served_dev_scores)

        REPORT.mkdir(exist_ok=True, parents=True)
        DOCS.mkdir(exist_ok=True, parents=True)
        plot_global(names, importance.tolist(), REPORT / "global_explanation.png", global_explanations["method"])
        plot_local(names, local_contributions.tolist(), REPORT / "local_explanation.png")
        report = {
            "status": "DEVELOPMENT_EXPLANATIONS__NO_FINAL_HOLDOUT",
            "model_id": lock["model_id"],
            "model_artifact_sha256": hashlib.sha256(ARTIFACT.read_bytes()).hexdigest(),
            "source_sha256": source_sha,
            "assignment_sha256": split_report["assignment_csv_sha256"],
            "method": global_explanations["method"],
            "explanation_scale": "raw_log_odds_not_probability_points",
            "calibration_applied_to_served_prediction": lock["selected_calibration"] != "none",
            "global_sample_seed": GLOBAL_SEED,
            "global_sample_rows": len(sampled),
            "global_sample_row_membership_sha256": hashlib.sha256(np.asarray(x_dev.index[sampled], dtype="<i8").tobytes()).hexdigest(),
            "transformed_feature_count": global_explanations["transformed_feature_count"],
            "global_mean_abs_log_odds": [
                {"feature": name, "mean_abs_log_odds": float(value)}
                for name, value in zip(names, importance)
            ],
            "fictional_prospect": dict(FICTIONAL_PROSPECT),
            "local": {
                "base_margin": float(local_explanations["base_margin"][0]),
                "raw_margin": float(local_explanations["raw_margin"][0]),
                "raw_probability": float(local_explanations["raw_probability"][0]),
                "served_probability": float(local_explanations["served_probability"][0]),
                "feature_log_odds_contributions": dict(zip(names, map(float, local_contributions))),
            },
            "max_additive_reconstruction_error": max(
                global_explanations["max_reconstruction_error"],
                local_explanations["max_reconstruction_error"],
            ),
            "dev_top_10_percent": ranking["fixed_10pct_capacity"],
            "subgroup_diagnostics": subgroups,
            "limits": [
                "Global views sampled only from development X and never final holdout.",
                "Local views use an invented prospect, not a real customer.",
                "Explanations are associative model attributions, not causal effects.",
            ],
        }
        (REPORT / "explanation_manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        (DOCS / "model_card.md").write_text(model_card_text(lock, split_report, dev_metrics, calibration, report), encoding="utf-8")
        print(f"Day-5 explanation: PASS; model ID: {lock['model_id']}; method: {report['method']}")
        print(f"Global development sample: {len(sampled)}; local prospect: FICTIONAL")
        print(f"Local served probability: {report['local']['served_probability']:.5f}; "
              f"reconstruction max error: {report['max_additive_reconstruction_error']:.2g}")
        print("Evidence: reports/explanation_manifest.json, reports/global_explanation.png, "
              "reports/local_explanation.png, docs/model_card.md")
        return 0
    except (OSError, ValueError, KeyError, TypeError, AssertionError, IndexError, AttributeError) as exc:
        print(f"LiftLens Day-5 FAILED: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
