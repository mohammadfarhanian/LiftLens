"""M0 Day 2: profile pinned UCI CSV, freeze splits, verify train-only transforms.

Run after scripts/audit_data.py; no model is trained or evaluated here.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

from liftlens.data import APPROVED_FEATURES, EXPECTED_COLUMN_ORDER, TARGET
from liftlens.preprocessing import build_preprocessor, select_approved_features
from liftlens.splits import (
    RANDOM_SEED, freeze_splits, load_frozen_assignments, make_split_assignments, split_report,
)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/bank-full.csv"
REPORT = ROOT / "reports"


def inspect_pinned_csv():
    source_file = REPORT / "source_manifest.json"
    if not source_file.exists() or not RAW.exists():
        raise ValueError("Run scripts/audit_data.py successfully before preparing Day 2")
    manifest = json.loads(source_file.read_text(encoding="utf-8"))
    digest = hashlib.sha256(RAW.read_bytes()).hexdigest()
    if digest != manifest["bank_full_sha256"]:
        raise ValueError("Source CSV changed since Day-1 source audit")
    frame = pd.read_csv(RAW, sep=";", keep_default_na=False)
    if tuple(frame.columns) != EXPECTED_COLUMN_ORDER:
        raise ValueError("Unexpected columns or order in raw CSV")
    if len(frame) != manifest["row_count"] or (frame[TARGET] == "yes").sum() != manifest["positive_count"]:
        raise ValueError("Source count/target changed since Day-1 audit")
    if not frame[TARGET].isin(["yes", "no"]).all():
        raise ValueError("Invalid target values")
    return frame, digest


def profile_data(frame: pd.DataFrame) -> dict:
    numeric = ["age", "balance", "pdays", "previous"]
    return {
        "rows": len(frame),
        "columns": len(frame.columns),
        "exact_duplicate_rows": int(frame.duplicated().sum()),
        "empty_string_counts": {col: int(frame[col].eq("").sum()) for col in frame.columns},
        "unknown_literal_counts": {col: int(frame[col].eq("unknown").sum()) for col in frame.columns},
        "numerical_ranges_approved": {
            name: {"min": float(frame[name].min()), "max": float(frame[name].max())}
            for name in numeric
        },
        "notes": [
            "Exact duplicates are row-level; no customer identifier exists to detect same customer across rows.",
            "The literal 'unknown' is kept as a category; pdays=-1 means no prior contact.",
            "Values such as balances and previous campaign counts are historical, not current live CRM data.",
        ],
    }


def main() -> int:
    try:
        frame, digest = inspect_pinned_csv()
        profile = profile_data(frame)
        assignments = make_split_assignments(frame[TARGET].to_numpy(), seed=RANDOM_SEED)
        manifest = split_report(assignments, frame[TARGET].to_numpy(), digest, seed=RANDOM_SEED)
        # Freeze membership FIRST. Only train and dev are used for preprocessing checks.
        freeze_splits(REPORT, assignments, manifest)
        checked = load_frozen_assignments(REPORT, digest, len(frame))
        if checked != assignments:
            raise ValueError("Frozen split load differs from assignments")

        train_ids = [i for i, value in enumerate(checked) if value == "train"]
        dev_ids = [i for i, value in enumerate(checked) if value == "dev"]
        x_train = select_approved_features(frame.iloc[train_ids])
        x_dev = select_approved_features(frame.iloc[dev_ids])
        preprocessor = build_preprocessor()
        # No fit or transform on calibration/holdout; calibration labels will be
        # used later ONLY for calibration and holdout labels for final evaluation.
        transformed_train = preprocessor.fit_transform(x_train)
        transformed_dev = preprocessor.transform(x_dev)
        feature_names = preprocessor.get_feature_names_out().tolist()
        if any("duration" in col or "campaign" in col for col in feature_names):
            raise ValueError("Forbidden feature reached preprocessing")
        audit = {
            "fitted_rows": len(train_ids),
            "fitted_split": "train",
            "dev_rows_transformed_without_fit": len(dev_ids),
            "approved_raw_features": list(APPROVED_FEATURES),
            "preprocessed_feature_count": len(feature_names),
            "train_matrix_shape": list(transformed_train.shape),
            "dev_matrix_shape": list(transformed_dev.shape),
            "note": "No preprocessor artifact persisted; later model-training must reinstantiate and fit exclusively on training data.",
        }
        REPORT.mkdir(parents=True, exist_ok=True)
        # Reports derived from one pinned CSV; safe to overwrite for identical split.
        (REPORT / "data_profile.json").write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
        (REPORT / "preprocessing_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
        print("LiftLens Day-2 frozen split and preprocessing audit: PASS")
        for split, values in manifest["counts"].items():
            print(f"{split}: {values['rows']:,} rows, {values['positives']:,} positives ({values['positive_prevalence']:.2%})")
        print(f"Approved features: {len(APPROVED_FEATURES)}; transformed columns: {len(feature_names)}")
        print("Evidence: reports/data_profile.json, split_assignments.csv, split_manifest.json, preprocessing_audit.json")
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"LiftLens Day-2 audit FAILED: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
