"""One development-only age PDP for the same locked scorer used by the API.

Run after scripts/explain.py. The pinned CSV is loaded for source validation,
but ONLY frozen development records enter the PDP scoring calculation.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from liftlens.data import APPROVED_FEATURES
from liftlens.pdp import AGE_GRID, age_partial_dependence
from liftlens.preprocessing import select_approved_features
from liftlens.scorer import PropensityScorer
from liftlens.splits import load_frozen_assignments
try:
    from scripts.prepare_data import inspect_pinned_csv
except ModuleNotFoundError:
    from prepare_data import inspect_pinned_csv

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports"
SAMPLE_SEED = 71
SAMPLE_SIZE = 160


def main() -> int:
    try:
        frame, source_sha = inspect_pinned_csv()
        membership = np.asarray(load_frozen_assignments(REPORT, source_sha, len(frame)))
        dev_row_ids = np.flatnonzero(membership == "dev")
        if not len(dev_row_ids):
            raise ValueError("No frozen development rows available for PDP")
        lock = json.loads((REPORT / "model_selection_lock.json").read_text(encoding="utf-8"))
        explanation = json.loads((REPORT / "explanation_manifest.json").read_text(encoding="utf-8"))
        if (lock["source_csv_sha256"] != source_sha
            or explanation["model_id"] != lock["model_id"]
            or explanation["source_sha256"] != source_sha):
            raise ValueError("PDP model/source identity differs from locked evidence")
        scorer = PropensityScorer.load(ROOT)
        if scorer.model_id != lock["model_id"]:
            raise ValueError("PDP scorer is not the locked production scorer")
        sample_ids = np.sort(np.random.default_rng(SAMPLE_SEED).choice(
            dev_row_ids, size=min(SAMPLE_SIZE, len(dev_row_ids)), replace=False,
        ))
        sample = select_approved_features(frame.iloc[sample_ids])
        if tuple(sample.columns) != APPROVED_FEATURES:
            raise ValueError("PDP features differ from inference schema")
        curve = age_partial_dependence(scorer, sample)
        digest = hashlib.sha256((ROOT / "artifacts" / "propensity_model.joblib").read_bytes()).hexdigest()
        if digest != explanation["model_artifact_sha256"]:
            raise ValueError("PDP artifact checksum does not match the served explanation")
        report = {
            "status": "DEVELOPMENT_ONLY_DESCRIPTIVE_PARTIAL_DEPENDENCE",
            "model_id": scorer.model_id,
            "model_artifact_sha256": digest,
            "source_csv_sha256": source_sha,
            "development_sample_seed": SAMPLE_SEED,
            "development_sample_rows": len(sample_ids),
            "development_row_ids_sha256": hashlib.sha256(np.asarray(sample_ids, dtype="<i8").tobytes()).hexdigest(),
            "modified_feature": "age",
            "age_grid": list(AGE_GRID),
            "curve": curve,
            "limitation": "Average model scores when age alone is varied while other historical fields stay fixed; correlated/unrealistic combinations are possible. NOT a causal effect or a recommended intervention. No holdout labels or data used.",
        }
        REPORT.mkdir(exist_ok=True, parents=True)
        text = json.dumps(report, indent=2, allow_nan=False) + "\n"
        report_path = REPORT / "pdp_manifest.json"
        if report_path.exists() and report_path.read_text(encoding="utf-8") != text:
            raise ValueError("Existing PDP report differs; refusing to overwrite without review")
        report_path.write_text(text, encoding="utf-8")
        fig, ax = plt.subplots(figsize=(6.8, 4.1))
        ax.plot([r["age"] for r in curve],
                [100 * r["mean_predicted_probability"] for r in curve], marker="o")
        ax.set(xlabel="Age substituted into development records (years)",
               ylabel="Mean model score (%)", title="Descriptive age partial dependence (development only)")
        ax.text(0.98, 0.03, "Model sensitivity, not a causal effect",
                transform=ax.transAxes, ha="right", fontsize=8)
        fig.tight_layout()
        fig.savefig(REPORT / "age_partial_dependence.png", dpi=130)
        plt.close(fig)
        print(f"Age PDP: PASS; model ID: {scorer.model_id}; development sample: {len(sample_ids)}")
        print("Evidence: reports/pdp_manifest.json, reports/age_partial_dependence.png")
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Age PDP FAILED: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
