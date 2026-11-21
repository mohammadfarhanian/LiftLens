"""One locked, reproducible holdout evaluation. No model/threshold selection.

Run after Day 5 and Day 6. Do NOT execute until model selection is frozen.
The public holdout is used here only for the final aggregate report.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from liftlens.data import APPROVED_FEATURES, TARGET
from liftlens.final_evaluation import holdout_comparison
from liftlens.preprocessing import select_approved_features
from liftlens.scorer import PropensityScorer
from liftlens.splits import load_frozen_assignments
from liftlens.train import fit_candidate
try:
    from scripts.prepare_data import REPORT, inspect_pinned_csv
except ModuleNotFoundError:
    from prepare_data import REPORT, inspect_pinned_csv

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = REPORT / "holdout_metrics.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_once_or_verify(path: Path, value: str) -> None:
    raw = value.encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f"Immutable final holdout report differs: refusing overwrite {path}")
        return
    path.write_bytes(raw)


def append_holdout_model_card(card: Path, report: dict) -> None:
    """Add one ID-anchored, idempotent holdout appendix; retain earlier caveats."""
    if not card.exists():
        raise ValueError("Model card missing; run scripts/explain.py first")
    content = card.read_text(encoding="utf-8")
    start, end = "<!-- BEGIN VERIFIED FINAL HOLDOUT -->", "<!-- END VERIFIED FINAL HOLDOUT -->"
    selected = report["comparison"]["metrics"]["locked_saved_model"]
    logistic = report["comparison"]["metrics"]["logistic_train_only"]
    block = f"""{start}
## Final retrospective holdout evaluation (executed locally)

- Model ID: `{report['model_id']}`; frozen source and split verified.
- Holdout: **{selected['n_rows']:,}** historical records, **{selected['n_positives']:,}** subscriptions ({selected['prevalence']:.2%} prevalence).
- Saved model: PR-AUC **{selected['average_precision_pr_auc']:.4f}**, AUROC **{selected['roc_auc']:.4f}**, Brier **{selected['brier']:.4f}**.
- Logistic train-only comparator: PR-AUC **{logistic['average_precision_pr_auc']:.4f}**, AUROC **{logistic['roc_auc']:.4f}**, Brier **{logistic['brier']:.4f}**.
- Fixed top-{report['comparison']['capacity_fraction']:.0%} holdout capacity: k={selected['top_k']['selected_k']}, precision **{selected['top_k']['precision_at_k']:.3f}**, retrospective lift **{selected['top_k']['lift_at_k']:.3f}×**.
- Baselines and complete precision/lift counts: `reports/holdout_metrics.json`.

**Limits:** Holdout here is only row-disjoint; no verified customer-disjoint or forward-time split. Subscription prevalence and lift are retrospective correlations, **not** measured incremental call impact, campaign ROI, or demonstrated future production performance. Owner approval, UI manual inspection and independent CI evidence remain separate gates.
{end}
"""
    if start in content or end in content:
        if content.count(start) != 1 or content.count(end) != 1:
            raise ValueError("Malformed model-card final holdout appendix")
        before, tail = content.split(start)
        _, after = tail.split(end)
        content = before.rstrip() + "\n\n" + block + after
    else:
        content = content.rstrip() + "\n\n" + block
    content = content.replace("**Final holdout: NOT EVALUATED.**", "**Final holdout: evaluated; see appendix below.**")
    content = content.replace("Holdout metrics remain pending for Day 7; no claims about unseen future customers or real operational impact.",
                              "Final holdout metrics appear in the appendix below; no claims about unseen future customers or real operational impact.")
    card.write_text(content, encoding="utf-8")


def make_case_study(report: dict) -> str:
    model = report["comparison"]["metrics"]["locked_saved_model"]
    logistic = report["comparison"]["metrics"]["logistic_train_only"]
    return f"""# LiftLens — portfolio case study DRAFT (not approved for publication)

## Client problem
A marketing manager has limited call capacity and wants to review which historical prospects a subscription-propensity model would rank highest.

## What was built
A reproducible UCI Bank Marketing classifier with an explicit pre-contact feature policy, a frozen retrospective stratified split, Logistic Regression and CatBoost candidates, separate calibration assessment, local/global explanation, one saved scorer, FastAPI and Streamlit.

## Verification results (local; retrospective holdout)
- Dataset: UCI Bank Marketing `bank-full.csv` (older full variant); source SHA-256: `{report['source_csv_sha256']}`.
- Locked model: **{report['model_family']}** (`{report['model_id']}`), calibration: **{report['calibration']}**.
- Holdout: **{model['n_rows']:,}** rows, **{model['n_positives']:,}** positives.
- Locked model: **PR-AUC {model['average_precision_pr_auc']:.4f}**, **AUROC {model['roc_auc']:.4f}**, **Brier {model['brier']:.4f}**.
- Logistic comparator: PR-AUC {logistic['average_precision_pr_auc']:.4f}.
- Predeclared 10% capacity: **k={model['top_k']['selected_k']}**, observed precision **{model['top_k']['precision_at_k']:.1%}**, retrospective lift **{model['top_k']['lift_at_k']:.2f}×**.

## Demo checklist (real footage only; not completed)
1. Feature eligibility audit: show banned `duration` and conservative exclusions.
2. Compare development PR-AUC and separate calibration decision; explain noncausal top-k meaning.
3. Show the global SHAP chart and fictional individual explanation.
4. Score the same fictional input through `/predict` and `/batch`, and send an invalid `duration` request (422).
5. Explain limitations and show the actual holdout report. Capture genuine screenshots and 90–120s screen recording after owner approval.

## Limitations and status
This is a historical response-propensity model, not an uplift estimator. The row-level randomized holdout does not establish generalization to future campaigns or new individuals. No production CRM, actual customers, causal ROI, or deployment is claimed. Public release is **PENDING** source-license/attribution review, PDP scope decision, independent reproducibility/CI, screenshot and owner sign-off.
"""


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate frozen LiftLens holdout without selection")
    parser.add_argument("--split", choices=("holdout",), default="holdout")
    args = parser.parse_args()
    assert args.split == "holdout"
    try:
        frame, source_sha = inspect_pinned_csv()
        assignments = load_frozen_assignments(REPORT, source_sha, len(frame))
        manifest = json.loads((REPORT / "split_manifest.json").read_text(encoding="utf-8"))
        lock_path = REPORT / "model_selection_lock.json"
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        dev = json.loads((REPORT / "dev_metrics.json").read_text(encoding="utf-8"))
        if lock.get("status") != "LOCKED_BEFORE_FINAL_HOLDOUT__M1_DAY4":
            raise ValueError("Missing pre-holdout model selection lock")
        if (lock.get("source_csv_sha256") != source_sha
            or lock.get("frozen_assignment_sha256") != manifest["assignment_csv_sha256"]
            or dev.get("preliminary_choice") != lock.get("selected_model_family")
            or dev.get("data_source_sha256") != source_sha):
            raise ValueError("Final holdout source/split/development/selection lock mismatch")
        if (lock.get("capacity_policy", {}).get("type") != "top_fraction_ranked"
            or lock.get("capacity_policy", {}).get("fraction") != 0.10):
            raise ValueError("Predeclared capacity policy is not the locked top 10%")
        scorer = PropensityScorer.load(ROOT)
        if scorer.model_id != lock["model_id"]:
            raise ValueError("Served scorer is inconsistent with model lock")
        a = np.asarray(assignments)
        train_idx = np.flatnonzero(a == "train")
        test_idx = np.flatnonzero(a == "holdout")
        if len(np.intersect1d(train_idx, test_idx)):
            raise ValueError("Training/holdout memberships overlap")
        x_train = select_approved_features(frame.iloc[train_idx]); y_train = (frame.iloc[train_idx][TARGET] == "yes").astype(int).to_numpy()
        x_test = select_approved_features(frame.iloc[test_idx]); y_test = (frame.iloc[test_idx][TARGET] == "yes").astype(int).to_numpy()
        if tuple(x_test.columns) != APPROVED_FEATURES:
            raise ValueError("Final holdout features violate pre-contact contract")
        if (len(y_train) != dev["train_rows"] or int(y_train.sum()) != dev["train_positives"]
            or len(y_test) != manifest["counts"]["holdout"]["rows"]
            or int(y_test.sum()) != manifest["counts"]["holdout"]["positives"]):
            raise ValueError("Frozen membership/counts differ from pre-holdout evidence")

        # The selected scorer is already fitted and its locked saved artifact is used unchanged.
        # The baseline is refit exclusively on frozen training rows; no holdout tuning occurs.
        logistic = fit_candidate("logistic", x_train, y_train)
        logistic_scores = logistic.predict_proba(x_test)[:, 1]
        # Match the actual FastAPI/Streamlit path, which bounds inference batches to 25.
        records = x_test.to_dict(orient="records")
        saved_scores = np.asarray([value for start in range(0, len(records), 25)
                                   for value in scorer.predict(records[start:start + 25])], dtype=float)
        comparison = holdout_comparison(
            y_train, y_test, saved_scores, logistic_scores,
            fraction=lock["capacity_policy"]["fraction"],
        )
        report = {
            "status": "FINAL_HOLDOUT_EVALUATED_WITH_LOCKED_SAVED_SCORER__RETROSPECTIVE_ONLY",
            "model_id": scorer.model_id,
            "model_family": scorer.model_family,
            "calibration": scorer.calibration,
            "source_csv_sha256": source_sha,
            "split_assignment_sha256": manifest["assignment_csv_sha256"],
            "model_selection_lock_sha256": sha256(lock_path),
            "model_artifact_sha256": sha256(ROOT / "artifacts" / "propensity_model.joblib"),
            "train_rows": len(y_train),
            "train_positives": int(y_train.sum()),
            "comparison": comparison,
            "model_selection_note": "Selection and fixed 10% capacity were frozen BEFORE evaluating this holdout; no reselection.",
            "limitations": [
                "Stratified row-random holdout; NOT time-forward or customer-disjoint.",
                "Historical subscription propensity is NOT causal effect of contact or measured ROI.",
                "No thresholds, calibration, model choice, or preprocessing were fitted on holdout labels.",
            ],
        }
        write_once_or_verify(OUTPUT, json.dumps(report, indent=2, allow_nan=False) + "\n")
        append_holdout_model_card(ROOT / "docs" / "model_card.md", report)
        case = ROOT / "docs" / "case_study.md"
        if case.exists() and case.read_text(encoding="utf-8") != make_case_study(report):
            raise ValueError("Existing case study differs; review manually rather than overwriting")
        case.write_text(make_case_study(report), encoding="utf-8")
        chosen = comparison["metrics"]["locked_saved_model"]
        print(f"FINAL RETROSPECTIVE HOLDOUT: model={scorer.model_family}, id={scorer.model_id}, n={chosen['n_rows']}, positives={chosen['n_positives']}")
        print(f"PR-AUC={chosen['average_precision_pr_auc']:.4f}, AUROC={chosen['roc_auc']:.4f}, Brier={chosen['brier']:.4f}")
        print(f"Top-{comparison['capacity_k']} precision={chosen['top_k']['precision_at_k']:.3f}, lift={chosen['top_k']['lift_at_k']:.3f}")
        print("Evidence: reports/holdout_metrics.json, docs/model_card.md, docs/case_study.md")
        return 0
    except (OSError, ValueError, KeyError, TypeError, AssertionError, ImportError, IndexError) as exc:
        print(f"FINAL holdout evaluation FAILED: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
