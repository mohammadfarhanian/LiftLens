"""Synthetic-only M0 split tests; no public-dataset performance claim."""
from __future__ import annotations

import hashlib

import numpy as np
import pytest

from liftlens.splits import (
    SPLIT_NAMES, csv_bytes_for_assignments, freeze_splits, load_frozen_assignments,
    make_split_assignments, split_report,
)


def labels() -> list[str]:
    return ["yes"] * 100 + ["no"] * 900


def test_split_membership_is_complete_disjoint_and_deterministic():
    targets = labels()
    a = make_split_assignments(targets)
    b = make_split_assignments(targets)
    assert a == b
    assert len(a) == len(targets)
    assert set(a) == set(SPLIT_NAMES)
    assert [a.count(name) for name in SPLIT_NAMES] == [600, 200, 100, 100]
    report = split_report(a, targets, "sha-expected")
    assert sum(report["counts"][name]["positives"] for name in SPLIT_NAMES) == 100
    assert all(report["counts"][name]["positives"] > 0 for name in SPLIT_NAMES)


def test_split_immutability_hash_and_source_binding(tmp_path):
    target = labels()
    assignment = make_split_assignments(target)
    report = split_report(assignment, target, "source-sha")
    freeze_splits(tmp_path, assignment, report)
    freeze_splits(tmp_path, assignment, report)  # exact rerun allowed
    assert load_frozen_assignments(tmp_path, "source-sha", len(target)) == assignment
    with pytest.raises(ValueError, match="different source"):
        load_frozen_assignments(tmp_path, "wrong-sha", len(target))
    with pytest.raises(ValueError, match="different source|differs"):
        freeze_splits(tmp_path, make_split_assignments(target, seed=99), report)
    file = tmp_path / "split_assignments.csv"
    file.write_bytes(file.read_bytes() + b"extra")
    with pytest.raises(ValueError, match="modified"):
        load_frozen_assignments(tmp_path, "source-sha", len(target))


def test_small_or_invalid_targets_cannot_create_unsafe_splits():
    with pytest.raises(ValueError, match="at least 8"):
        make_split_assignments(["no"] * 30 + ["yes"] * 3)
    with pytest.raises(ValueError, match="both 'yes' and 'no'"):
        make_split_assignments(["no"] * 20)


def test_manifest_assignment_checksum_is_reproducible():
    target = labels()
    assignment = make_split_assignments(target)
    report = split_report(assignment, target, "source-sha")
    assert report["assignment_csv_sha256"] == hashlib.sha256(
        csv_bytes_for_assignments(assignment)
    ).hexdigest()
