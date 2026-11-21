import json

import pytest

from scripts.calibrate import load_dev_choice, write_once_or_verify


def test_policy_lock_refuses_changed_decision(tmp_path):
    location = tmp_path / "policy.json"
    write_once_or_verify(location, {"family": "logistic", "capacity": 0.1})
    before = location.read_bytes()
    write_once_or_verify(location, {"capacity": 0.1, "family": "logistic"})
    with pytest.raises(ValueError, match="refusing overwrite"):
        write_once_or_verify(location, {"family": "catboost", "capacity": 0.1})
    assert location.read_bytes() == before


def test_untrusted_dev_evidence_is_rejected(monkeypatch, tmp_path):
    from scripts import calibrate
    monkeypatch.setattr(calibrate, "REPORT", tmp_path)
    (tmp_path / "dev_metrics.json").write_text(json.dumps({
        "status": "WRONG", "data_source_sha256": "abc", "seed": 42,
        "approved_features": [], "candidate_settings": {}, "train_rows": 1, "dev_rows": 1,
    }))
    with pytest.raises(ValueError, match="Development evidence"):
        load_dev_choice("abc", 1, 1)
