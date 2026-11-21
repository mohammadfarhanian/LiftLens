"""One production-path scoring object shared by FastAPI and the local dashboard.

Loads only the local, trusted joblib artifact made by scripts/calibrate.py.
Does not use test labels, read the raw CSV, or train anything at serve time.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Mapping

import joblib
import numpy as np
import pandas as pd

from liftlens.calibration import calibrated_probabilities
from liftlens.data import APPROVED_FEATURES
from liftlens.explain import explain_raw_margin, validate_saved_bundle

ROOT = Path(__file__).resolve().parents[2]


class PropensityScorer:
    """Owns ONE validated saved pipeline + optional calibration map."""

    def __init__(self, bundle: Mapping, lock: dict):
        validate_saved_bundle(
            bundle, lock,
            source_sha=lock["source_csv_sha256"],
            assignment_sha=lock["frozen_assignment_sha256"],
        )
        self._bundle = bundle
        self.model_id: str = lock["model_id"]
        self.model_family: str = lock["selected_model_family"]
        self.calibration: str = lock["selected_calibration"]

    @classmethod
    def load(cls, root: Path = ROOT) -> "PropensityScorer":
        root = Path(root)
        lock_path = root / "reports" / "model_selection_lock.json"
        artifact_path = root / "artifacts" / "propensity_model.joblib"
        if not lock_path.is_file() or not artifact_path.is_file():
            raise FileNotFoundError(
                "Locked model files missing. Run 'uv run python scripts/calibrate.py' first."
            )
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        explanation_path = root / "reports" / "explanation_manifest.json"
        if not explanation_path.is_file():
            raise FileNotFoundError("Day-5 explanation manifest missing; run scripts/explain.py first")
        explanation = json.loads(explanation_path.read_text(encoding="utf-8"))
        actual_sha = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
        if (explanation.get("model_id") != lock.get("model_id")
                or explanation.get("model_artifact_sha256") != actual_sha
                or explanation.get("source_sha256") != lock.get("source_csv_sha256")
                or explanation.get("assignment_sha256") != lock.get("frozen_assignment_sha256")):
            raise ValueError("Saved artifact changed since Day 5; model/explanation evidence disagrees")
        # joblib uses pickle: NEVER load a file supplied by an API user or a stranger.
        bundle = joblib.load(artifact_path)
        return cls(bundle, lock)

    def predict(self, prospects: list[dict]) -> list[float]:
        """Score bounded, API-validated *fictional* or authorized prospect records.

        Input is validated at the HTTP boundary, and schema/finite checks are
        repeated here to protect this path when used by Streamlit or a script.
        """
        if not 1 <= len(prospects) <= 25:
            raise ValueError("Prediction batch must contain 1 to 25 prospects")
        required = set(APPROVED_FEATURES)
        for record in prospects:
            if not isinstance(record, dict) or set(record) != required:
                raise ValueError("Prediction needs exactly the 11 approved pre-contact features")
        x = pd.DataFrame(prospects).loc[:, list(APPROVED_FEATURES)]
        values = calibrated_probabilities(
            self._bundle["calibrator"],
            self._bundle["model"].predict_proba(x)[:, 1],
        )
        probabilities = np.asarray(values, dtype=float)
        if len(probabilities) != len(prospects) or not np.isfinite(probabilities).all():
            raise ValueError("Scorer returned invalid predictions")
        if not ((probabilities >= 0) & (probabilities <= 1)).all():
            raise ValueError("Scorer returned probabilities outside [0, 1]")
        return [float(p) for p in probabilities]

    def explain(self, prospect: dict) -> dict:
        if set(prospect) != set(APPROVED_FEATURES):
            raise ValueError("Local explanation needs exactly the approved features")
        frame = pd.DataFrame([prospect]).loc[:, list(APPROVED_FEATURES)]
        result = explain_raw_margin(self._bundle, frame)
        served = self.predict([prospect])[0]
        if not np.isclose(served, result["served_probability"][0], atol=1e-10):
            raise ValueError("Model and explanation probability mismatch")
        return {
            "method": result["method"],
            "model_id": self.model_id,
            "served_probability": served,
            "scale": "raw_log_odds_not_probability_points",
            "base_log_odds": float(result["base_margin"][0]),
            "contributions": dict(zip(result["feature_names"],
                                      map(float, result["contributions"][0]))),
        }
