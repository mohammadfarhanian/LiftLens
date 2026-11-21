"""Frozen row-level data partitions. No model fitting or metric calculation here.

The UCI bank-full dataset lacks customer IDs and trustworthy full timestamps.
Thus this is a *retrospective* stratified split, not a temporal or customer-
disjoint validation. Target labels are used ONLY to stratify membership and
record class counts here; training/evaluation code must never use holdout for
model or threshold decisions.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

SPLIT_NAMES = ("train", "dev", "calibration", "holdout")
RANDOM_SEED = 42
SPLIT_FRACTIONS = {"train": 0.60, "dev": 0.20, "calibration": 0.10, "holdout": 0.10}


def make_split_assignments(labels: list[str] | np.ndarray, *, seed: int = RANDOM_SEED) -> list[str]:
    """Return a split name per original row, deterministically.

    Only the target is used for stratification. Error early when tiny fixture
    class counts cannot support four stratified partitions.
    """
    labels = np.asarray(labels)
    if labels.ndim != 1 or len(labels) == 0:
        raise ValueError("Expected a nonempty, one-dimensional target")
    if set(labels.tolist()) != {"yes", "no"}:
        raise ValueError("Targets must contain both 'yes' and 'no' only")
    if min(Counter(labels.tolist()).values()) < 8:
        raise ValueError("Need at least 8 examples per class to create four stratified partitions")

    indices = np.arange(len(labels))
    try:
        train, other = train_test_split(
            indices, train_size=0.60, random_state=seed, stratify=labels
        )
        dev, last = train_test_split(
            other, train_size=0.50, random_state=seed + 1, stratify=labels[other]
        )
        calibration, holdout = train_test_split(
            last, train_size=0.50, random_state=seed + 2, stratify=labels[last]
        )
    except ValueError as exc:
        raise ValueError(f"Insufficient positives/negatives for four-way stratification: {exc}") from exc

    assignment = [""] * len(labels)
    for split, ids in zip(SPLIT_NAMES, (train, dev, calibration, holdout)):
        for row_id in ids:
            assignment[int(row_id)] = split
    if any(not split for split in assignment):
        raise AssertionError("An input row was not assigned exactly one split")
    return assignment


def csv_bytes_for_assignments(assignment: list[str]) -> bytes:
    if any(split not in SPLIT_NAMES for split in assignment):
        raise ValueError("Unknown split in assignments")
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(("row_id", "split"))
    writer.writerows((row_id, split) for row_id, split in enumerate(assignment))
    return buffer.getvalue().encode("utf-8")


def split_report(assignment: list[str], labels: list[str] | np.ndarray, source_sha: str,
                 *, seed: int = RANDOM_SEED) -> dict:
    if len(assignment) != len(labels):
        raise ValueError("Assignment and label lengths differ")
    counts = {}
    for split in SPLIT_NAMES:
        ids = [i for i, s in enumerate(assignment) if s == split]
        positives = sum(labels[i] == "yes" for i in ids)
        counts[split] = {
            "rows": len(ids),
            "positives": int(positives),
            "negatives": len(ids) - int(positives),
            "positive_prevalence": round(int(positives) / len(ids), 8) if ids else 0.0,
        }
        if not ids or positives == 0 or positives == len(ids):
            raise ValueError(f"{split} partition empty or contains only one class")
    serialized = csv_bytes_for_assignments(assignment)
    return {
        "strategy": "stratified_row_random_retrospective_only",
        "seed": seed,
        "requested_fractions": SPLIT_FRACTIONS,
        "source_csv_sha256": source_sha,
        "row_identity": "zero-based CSV record position, scoped to pinned source SHA-256; NOT customer ID",
        "assignment_csv_sha256": hashlib.sha256(serialized).hexdigest(),
        "counts": counts,
        "limitations": (
            "No stable customer ID or trustworthy complete timestamp. Split is neither "
            "customer-disjoint nor prospectively evaluated; same customer may appear in multiple splits."
        ),
    }


def freeze_splits(report_dir: Path, assignment: list[str], report: dict) -> None:
    """Write once or verify byte-for-byte stable reruns; never silently replace."""
    report_dir.mkdir(parents=True, exist_ok=True)
    assignment_path = report_dir / "split_assignments.csv"
    manifest_path = report_dir / "split_manifest.json"
    content = csv_bytes_for_assignments(assignment)
    manifest = (json.dumps(report, indent=2) + "\n").encode("utf-8")
    if assignment_path.exists() != manifest_path.exists():
        raise ValueError("Partial frozen split files present; investigate before proceeding")
    if assignment_path.exists():
        if assignment_path.read_bytes() != content or manifest_path.read_bytes() != manifest:
            raise ValueError("Frozen split differs from current dataset/config. Refusing overwrite")
        return
    # Write immutable-on-rerun artifacts. A partial write is detected next time.
    assignment_path.write_bytes(content)
    manifest_path.write_bytes(manifest)


def load_frozen_assignments(report_dir: Path, source_sha: str, expected_rows: int) -> list[str]:
    """Training-time loader must verify source identity and membership checksum."""
    manifest = json.loads((report_dir / "split_manifest.json").read_text(encoding="utf-8"))
    if manifest["source_csv_sha256"] != source_sha:
        raise ValueError("Split is bound to a different source CSV SHA-256")
    raw = (report_dir / "split_assignments.csv").read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest["assignment_csv_sha256"]:
        raise ValueError("Frozen assignment CSV was modified")
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8")))
    assignment = []
    for row_id, row in enumerate(reader):
        if set(row) != {"row_id", "split"} or row["row_id"] != str(row_id):
            raise ValueError("Frozen row IDs changed or columns differ")
        if row["split"] not in SPLIT_NAMES:
            raise ValueError("Invalid frozen split name")
        assignment.append(row["split"])
    if len(assignment) != expected_rows:
        raise ValueError("Frozen split count does not match source rows")
    return assignment
