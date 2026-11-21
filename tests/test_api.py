"""Synthetic boundary tests. Real socket smoke is scripts/smoke_api.py."""

from __future__ import annotations


import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from liftlens.api import Prospect, create_app
from liftlens.data import APPROVED_FEATURES, EXCLUDED_FEATURES
from liftlens.explain import FICTIONAL_PROSPECT
from liftlens.scorer import PropensityScorer
from liftlens.train import fit_candidate


@pytest.fixture(scope="module")
def client():
    records = [dict(FICTIONAL_PROSPECT, age=25 + i % 30, balance=i * 100 - 1000,
                    job="management" if i % 2 else "technician") for i in range(70)]
    model = fit_candidate("logistic", pd.DataFrame(records).loc[:, list(APPROVED_FEATURES)],
                          np.asarray([i % 3 == 0 for i in range(70)], dtype=int))
    lock = {
        "status": "LOCKED_BEFORE_FINAL_HOLDOUT__M1_DAY4",
        "model_id": "fictional-fixture", "selected_model_family": "logistic",
        "selected_calibration": "none", "source_csv_sha256": "source",
        "frozen_assignment_sha256": "split",
    }
    scorer = PropensityScorer({"model": model, "calibrator": None,
                               "features": list(APPROVED_FEATURES),
                               "model_id": "fictional-fixture", "policy": lock}, lock)
    with TestClient(create_app(scorer)) as test_client:
        yield test_client


def test_health_and_single_batch_parity(client):
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok", "model_loaded": True, "model_id": "fictional-fixture"}
    single = client.post("/predict", json=FICTIONAL_PROSPECT)
    assert single.status_code == 200, single.text
    predicted = single.json()
    assert predicted["model_id"] == "fictional-fixture"
    assert 0 <= predicted["probability"] <= 1
    assert set(predicted) == {"probability", "model_id", "model_family", "calibration"}
    batch = client.post("/batch", json={"prospects": [FICTIONAL_PROSPECT] * 3})
    assert batch.status_code == 200, batch.text
    assert batch.json() == {"count": 3, "predictions": [predicted] * 3}


@pytest.mark.parametrize("field,value", [
    ("duration", 100), ("campaign", 1), ("contact", "cellular"),
    ("month", "may"), ("day", 12), ("unexpected", True),
])
def test_extra_fields_rejected_with_422(client, field, value):
    response = client.post("/predict", json={**FICTIONAL_PROSPECT, field: value})
    assert response.status_code == 422
    assert any(err["type"] == "extra_forbidden" for err in response.json()["detail"])


@pytest.mark.parametrize("changed", [
    {"job": "astronaut"}, {"age": -3}, {"age": "40"}, {"age": 130},
    {"pdays": -2}, {"previous": -1}, {"balance": "inf"},
    {"poutcome": "pending"}, {"housing": "maybe"},
])
def test_invalid_value_rejected(client, changed):
    assert client.post("/predict", json={**FICTIONAL_PROSPECT, **changed}).status_code == 422


def test_missing_fields_and_batch_bounds(client):
    bad = dict(FICTIONAL_PROSPECT)
    bad.pop("job")
    assert client.post("/predict", json=bad).status_code == 422
    assert client.post("/batch", json={"prospects": []}).status_code == 422
    assert client.post("/batch", json={"prospects": [FICTIONAL_PROSPECT] * 26}).status_code == 422
    assert client.post("/batch", json={"prospects": [{**FICTIONAL_PROSPECT, "duration": 3}]}).status_code == 422
    assert client.post("/batch", json={"prospects": [FICTIONAL_PROSPECT], "extra": 0}).status_code == 422


def test_input_schema_exactly_approved_and_model_independent_of_leakage():
    assert set(Prospect.model_fields) == set(APPROVED_FEATURES)
    assert not set(EXCLUDED_FEATURES) & set(Prospect.model_fields)
    assert Prospect.model_validate(FICTIONAL_PROSPECT).model_dump() == FICTIONAL_PROSPECT


def test_saved_model_and_explanation_have_single_scoring_path(client):
    scorer = client.app.state.scorer
    local = scorer.explain(FICTIONAL_PROSPECT)
    response = client.post("/predict", json=FICTIONAL_PROSPECT)
    assert response.status_code == 200
    assert abs(local["served_probability"] - response.json()["probability"]) < 1e-12
    assert local["model_id"] == response.json()["model_id"]
    assert set(local["contributions"]) == set(APPROVED_FEATURES)


def test_missing_artifact_and_modified_artifact_refused(tmp_path, client):
    with pytest.raises(FileNotFoundError):
        PropensityScorer.load(tmp_path)
    scorer = client.app.state.scorer
    artifact = tmp_path / "artifacts" / "propensity_model.joblib"
    artifact.parent.mkdir(parents=True)
    joblib.dump(scorer._bundle, artifact)
    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "model_selection_lock.json").write_text(json.dumps(scorer._bundle["policy"]))
    manifest = {
        "model_id": scorer.model_id,
        "model_artifact_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
        "source_sha256": "source", "assignment_sha256": "split",
    }
    (reports / "explanation_manifest.json").write_text(json.dumps(manifest))
    loaded = PropensityScorer.load(tmp_path)
    assert loaded.predict([FICTIONAL_PROSPECT]) == scorer.predict([FICTIONAL_PROSPECT])
    artifact.write_bytes(artifact.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="changed since Day 5"):
        PropensityScorer.load(tmp_path)
