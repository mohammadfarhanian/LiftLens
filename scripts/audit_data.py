"""Download a single official UCI bank-full.csv variant, verify and document it.

Usage: uv run python scripts/audit_data.py
Offline option: uv run python scripts/audit_data.py --local-csv /path/bank-full.csv

This script does not train a model or inspect any train/test split.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from liftlens.data import (
    APPROVED_FEATURES,
    DATASET_VARIANT,
    EXCLUDED_FEATURES,
    SOURCE_PAGE,
    SOURCE_URL,
    feature_audit_rows,
    inspect_csv_bytes,
)

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / DATASET_VARIANT
REPORT_DIR = ROOT / "reports"


def sha256(contents: bytes) -> str:
    return hashlib.sha256(contents).hexdigest()


def extract_official_csv(archive_bytes: bytes) -> tuple[bytes, str]:
    """Find bank-full.csv in official UCI outer ZIP, optionally inside bank.zip."""
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as outer:
        direct = [name for name in outer.namelist() if name.endswith("/bank-full.csv") or name == "bank-full.csv"]
        if len(direct) == 1:
            return outer.read(direct[0]), direct[0]
        if len(direct) > 1:
            raise ValueError("Ambiguous dataset: multiple bank-full.csv files in UCI archive")
        nested = [name for name in outer.namelist() if name.endswith("/bank.zip") or name == "bank.zip"]
        if len(nested) != 1:
            raise ValueError("Could not identify exactly one bank.zip in official archive")
        with zipfile.ZipFile(io.BytesIO(outer.read(nested[0]))) as inner:
            candidates = [name for name in inner.namelist() if name.endswith("/bank-full.csv") or name == "bank-full.csv"]
            if len(candidates) != 1:
                raise ValueError("Could not identify exactly one bank-full.csv in nested bank.zip")
            return inner.read(candidates[0]), f"{nested[0]} -> {candidates[0]}"


def acquire_source(local_csv: Path | None) -> tuple[bytes, str, str | None]:
    if local_csv is not None:
        return local_csv.read_bytes(), f"local file supplied: {local_csv.name}", None
    if RAW_PATH.exists():
        return RAW_PATH.read_bytes(), "previously downloaded local data/raw/bank-full.csv", None
    request = urllib.request.Request(SOURCE_URL, headers={"User-Agent": "LiftLens-Research/0.1"})
    try:
        with urllib.request.urlopen(request, timeout=40) as response:
            archive_bytes = response.read()
    except urllib.error.URLError as exc:
        raise RuntimeError(
            "Official UCI download failed. Check your connection, then retry; "
            "or use --local-csv with the official bank-full.csv."
        ) from exc
    csv_bytes, member = extract_official_csv(archive_bytes)
    return csv_bytes, f"official UCI download: {member}", sha256(archive_bytes)


def freeze_source(manifest: dict, manifest_path: Path) -> None:
    if not manifest_path.exists():
        return
    previous = json.loads(manifest_path.read_text(encoding="utf-8"))
    previous_hash = previous.get("bank_full_sha256")
    if previous_hash and previous_hash != manifest["bank_full_sha256"]:
        raise ValueError(
            "Existing source manifest pins a different bank-full.csv SHA-256. "
            "Do not silently change the dataset; review and document the source change."
        )


def write_reports(manifest: dict) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = REPORT_DIR / "source_manifest.json"
    freeze_source(manifest, manifest_path)
    # Avoid overwriting first-acquisition timestamp on reruns.
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["first_verified_at_utc"] = old.get("first_verified_at_utc", manifest["first_verified_at_utc"])
        if manifest["source_archive_sha256"] is None:
            manifest["source_archive_sha256"] = old.get("source_archive_sha256")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    rows = feature_audit_rows()
    with (REPORT_DIR / "feature_audit.csv").open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    ledger = f"""# LiftLens Day-1 source ledger

- Official source: {SOURCE_PAGE}
- Download URL: {SOURCE_URL}
- Selected variant: `{DATASET_VARIANT}` (older full dataset, not a 10% sample)
- Source detail: {manifest['source_detail']}
- Source archive SHA-256: `{manifest['source_archive_sha256'] or 'unavailable (local CSV)'}`
- Raw CSV SHA-256: `{manifest['bank_full_sha256']}`
- Verified locally at (UTC): {manifest['first_verified_at_utc']}
- Rows: {manifest['row_count']:,}; columns including target: {manifest['column_count']}
- Target `y`: yes={manifest['positive_count']:,}, no={manifest['negative_count']:,}
- Observed positive prevalence: {manifest['positive_prevalence']:.4%}
- Dataset license: Creative Commons Attribution 4.0 International (CC BY 4.0), per UCI page.
- Approved pre-call features (provisional operational assumption): {', '.join(APPROVED_FEATURES)}
- Excluded features: {', '.join(EXCLUDED_FEATURES)}

## Interpretation limits

UCI describes this variant as ordered by date, but the file does not include a
complete timestamp or stable customer ID. Day 2 must explicitly choose and
freeze the split; no prospective or customer-disjoint claim is justified yet.

UCI documents `duration` as unavailable before a call. Current-call metadata
(`contact`, `day`, `month`, `campaign`) are also excluded conservatively.
History fields are usable only if the bank could access them before outreach.

The dataset describes historical contacted records, not a randomized treatment
study. Propensity/ranking results must not be presented as causal uplift or ROI.
"""
    (REPORT_DIR / "source_ledger.md").write_text(ledger, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-csv", type=Path, help="Official bank-full.csv, already downloaded")
    args = parser.parse_args()
    try:
        raw, detail, archive_hash = acquire_source(args.local_csv)
        stats = inspect_csv_bytes(raw)
        manifest = {
            "source_url": SOURCE_URL,
            "source_page": SOURCE_PAGE,
            "source_detail": detail,
            "variant": DATASET_VARIANT,
            "bank_full_sha256": sha256(raw),
            "source_archive_sha256": archive_hash,
            "first_verified_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            **stats,
        }
        # Verify old source manifest *before* changing the locally stored data.
        REPORT_DIR.mkdir(parents=True, exist_ok=True)
        freeze_source(manifest, REPORT_DIR / "source_manifest.json")
        RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
        RAW_PATH.write_bytes(raw)
        write_reports(manifest)
    except (OSError, ValueError, RuntimeError, zipfile.BadZipFile, UnicodeError) as exc:
        print(f"LiftLens source audit FAILED: {exc}", file=sys.stderr)
        return 1
    print("LiftLens Day-1 source audit: PASS")
    print(f"Rows: {stats['row_count']:,}; positives: {stats['positive_count']:,} ({stats['positive_prevalence']:.2%})")
    print(f"Raw CSV SHA-256: {manifest['bank_full_sha256']}")
    print("Evidence: reports/source_ledger.md, reports/feature_audit.csv, reports/source_manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
