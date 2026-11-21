"""M0 / Day 1: unit tests use tiny synthetic inputs, not public-dataset metrics."""

from __future__ import annotations

import io
import zipfile

import pytest

from liftlens.data import (
    APPROVED_FEATURES,
    EXCLUDED_FEATURES,
    EXPECTED_COLUMN_ORDER,
    FEATURE_POLICY,
    feature_audit_rows,
    inspect_csv_bytes,
)
from scripts.audit_data import extract_official_csv


EXPECTED_APPROVED = {
    "age", "job", "marital", "education", "default", "balance", "housing", "loan",
    "pdays", "previous", "poutcome",
}
EXPECTED_EXCLUDED = {"contact", "day", "month", "duration", "campaign"}


def make_csv(rows: list[tuple[str, ...]]) -> bytes:
    from csv import writer

    data = io.StringIO(newline="")
    output = writer(data, delimiter=";", lineterminator="\n")
    output.writerow(EXPECTED_COLUMN_ORDER)
    output.writerows(rows)
    return data.getvalue().encode("utf-8")


def sample_row(label: str) -> tuple[str, ...]:
    return (
        "42", "technician", "married", "secondary", "no", "1200", "yes", "no",
        "cellular", "7", "may", "130", "1", "-1", "0", "unknown", label,
    )


def test_exact_feature_contract_and_leakage_bans():
    actual = [policy.feature for policy in FEATURE_POLICY]
    assert len(actual) == 16
    assert len(actual) == len(set(actual))
    assert set(actual) == set(EXPECTED_COLUMN_ORDER) - {"y"}
    assert set(APPROVED_FEATURES) == EXPECTED_APPROVED
    assert set(EXCLUDED_FEATURES) == EXPECTED_EXCLUDED
    assert "duration" not in APPROVED_FEATURES
    assert "campaign" not in APPROVED_FEATURES


def test_feature_audit_is_exportable_and_covers_every_field():
    rows = feature_audit_rows()
    assert len(rows) == 16
    assert all(set(row) == {"feature", "source_meaning", "observed_when", "allow_in_model", "reason"} for row in rows)
    assert all(row["reason"] for row in rows)
    assert {row["feature"] for row in rows if row["allow_in_model"] == "true"} == EXPECTED_APPROVED
    assert next(row for row in rows if row["feature"] == "duration")["allow_in_model"] == "false"


def test_csv_schema_target_and_counts_using_synthetic_fixture():
    report = inspect_csv_bytes(make_csv([sample_row("yes"), sample_row("no")]), expected_rows=None)
    assert (report["row_count"], report["positive_count"], report["negative_count"]) == (2, 1, 1)
    assert report["positive_prevalence"] == 0.5


def test_invalid_target_rejected():
    with pytest.raises(ValueError, match="invalid target"):
        inspect_csv_bytes(make_csv([sample_row("maybe")]), expected_rows=None)


def test_unexpected_or_subset_variant_rejected():
    with pytest.raises(ValueError, match="Expected 45211 rows"):
        inspect_csv_bytes(make_csv([sample_row("yes")]))
    with pytest.raises(ValueError, match="Incorrect UCI"):
        inspect_csv_bytes(b"age;job;y\n50;admin.;no\n", expected_rows=None)


def test_nested_uci_zip_extracts_exact_variant():
    sample = make_csv([sample_row("yes")])
    nested_bytes = io.BytesIO()
    with zipfile.ZipFile(nested_bytes, "w") as inner:
        inner.writestr("bank-full.csv", sample)
        inner.writestr("bank.csv", b"smaller sample should never be used")
    outer_bytes = io.BytesIO()
    with zipfile.ZipFile(outer_bytes, "w") as outer:
        outer.writestr("bank+marketing/bank.zip", nested_bytes.getvalue())
    extracted, member = extract_official_csv(outer_bytes.getvalue())
    assert extracted == sample
    assert member.endswith("bank.zip -> bank-full.csv")


def test_pinned_dataset_hash_cannot_silently_change(tmp_path):
    import json
    from scripts.audit_data import freeze_source

    manifest = tmp_path / "source_manifest.json"
    manifest.write_text(json.dumps({"bank_full_sha256": "same-hash"}), encoding="utf-8")
    freeze_source({"bank_full_sha256": "same-hash"}, manifest)
    with pytest.raises(ValueError, match="different bank-full.csv SHA-256"):
        freeze_source({"bank_full_sha256": "changed-hash"}, manifest)
