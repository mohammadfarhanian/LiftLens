"""Run real local checks and write a candid engineering acceptance report.

This script does not claim GitHub CI or manual browser/UI inspection passed.
Run AFTER scripts/evaluate.py --split holdout.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports"


def command(args: list[str], *, timeout: int) -> dict:
    try:
        result = subprocess.run(args, cwd=ROOT, capture_output=True, text=True,
                                timeout=timeout, check=False)
        return {"passed": result.returncode == 0, "exit_code": result.returncode,
                "stdout": result.stdout[-6000:].strip(),
                "stderr": result.stderr[-3000:].strip()}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"passed": False, "exit_code": "NOT_COMPLETED", "stdout": "", "stderr": str(exc)}


def verify_files() -> dict:
    required = ("source_manifest.json", "split_manifest.json", "model_selection_lock.json",
                "dev_metrics.json", "calibration.json", "explanation_manifest.json",
                "holdout_metrics.json", "http_smoke.json", "pdp_manifest.json")
    sources = {name: json.loads((REPORT / name).read_text(encoding="utf-8")) for name in required}
    src, split, lock, dev, cal, explanation, holdout, smoke, pdp = (sources[name] for name in required)
    model_path = ROOT / "artifacts" / "propensity_model.joblib"
    model_sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
    checks = {
        "model_id_consistent": (
            lock["model_id"] == cal["model_id"] == explanation["model_id"]
            == holdout["model_id"] == smoke["model_id"]),
        "source_and_frozen_split_consistent": (
            src["bank_full_sha256"] == lock["source_csv_sha256"]
            == explanation["source_sha256"] == holdout["source_csv_sha256"]
            and split["assignment_csv_sha256"] == lock["frozen_assignment_sha256"]
            == explanation["assignment_sha256"] == holdout["split_assignment_sha256"]),
        "artifact_sha_consistent": (
            explanation["model_artifact_sha256"] == model_sha == holdout["model_artifact_sha256"]),
        "lock_precedes_holdout_by_status_contract": (
            lock["status"] == "LOCKED_BEFORE_FINAL_HOLDOUT__M1_DAY4"
            and holdout["model_selection_lock_sha256"] == hashlib.sha256(
                (REPORT / "model_selection_lock.json").read_bytes()).hexdigest()),
        "holdout_cohort_count_consistent": (
            holdout["comparison"]["metrics"]["locked_saved_model"]["n_rows"]
            == split["counts"]["holdout"]["rows"]),
        "real_local_http_successful": (
            smoke["status"] == "REAL_LOCALHOST_HTTP_PASS__FICTIONAL_PROSPECT_ONLY"
            and all(smoke["checks"].get(route) == 200 for route in ("health", "predict", "batch"))
            and smoke["checks"].get("post_call_duration") == 422
            and smoke["checks"].get("batch_individual_probability_parity") is True),
        "case_study_and_model_card_written": (
            (ROOT / "docs" / "case_study.md").exists()
            and "<!-- BEGIN VERIFIED FINAL HOLDOUT -->" in
            (ROOT / "docs" / "model_card.md").read_text(encoding="utf-8")),
        "development_choice_matches_final_lock": (
            dev["preliminary_choice"] == lock["selected_model_family"]),
        "pdp_same_served_artifact_and_development_only": (
            pdp["status"] == "DEVELOPMENT_ONLY_DESCRIPTIVE_PARTIAL_DEPENDENCE"
            and pdp["model_id"] == lock["model_id"]
            and pdp["source_csv_sha256"] == lock["source_csv_sha256"]
            and pdp["model_artifact_sha256"] == model_sha
            and pdp["development_sample_rows"] > 0
            and len(pdp["curve"]) == len(pdp["age_grid"])
            and (REPORT / "age_partial_dependence.png").is_file()),
    }
    if not all(checks.values()):
        raise ValueError("Inconsistent evidence: " + ", ".join(k for k, v in checks.items() if not v))
    return {"checks": checks, "model_id": lock["model_id"],
            "source_sha256": lock["source_csv_sha256"], "model_sha256": model_sha}


def main() -> int:
    checks = {}
    try:
        checks = verify_files()
        test = command([sys.executable, "-m", "pytest", "-q"], timeout=180)
        smoke = command([sys.executable, "scripts/smoke_api.py"], timeout=90)
        packages = {}
        for p in ("numpy", "pandas", "scikit-learn", "catboost", "fastapi", "streamlit", "pytest"):
            try:
                packages[p] = importlib.metadata.version(p)
            except importlib.metadata.PackageNotFoundError:
                packages[p] = "NOT_INSTALLED"
        uv = command(["uv", "--version"], timeout=10)
        git = command(["git", "rev-parse", "HEAD"], timeout=10)
        git_status = command(["git", "status", "--porcelain"], timeout=10)
        all_ok = test["passed"] and smoke["passed"]
        lines = [
            "# LiftLens — M3 local engineering acceptance evidence",
            "",
            f"- Verification run (UTC): {datetime.now(timezone.utc).isoformat()}",
            f"- Automation state: **{'LOCAL_CHECKS_PASSED' if all_ok else 'LOCAL_CHECKS_FAILED'}**",
            "- **NOT** ENGINEERING_VERIFIED or PORTFOLIO_READY: manual demo, scope approval, independent CI and rights review remain open.",
            f"- OS: `{platform.platform()}`",
            f"- Python: `{platform.python_version()}`",
            f"- uv: `{uv['stdout'] if uv['passed'] else 'not recorded'}`",
            f"- Git HEAD **at verification time** (not proof of a clean tree): `{git['stdout'] if git['passed'] else 'not available'}`",
            f"- Git worktree at verification time: **{'DIRTY / uncommitted files present' if git_status['passed'] and git_status['stdout'] else 'CLEAN' if git_status['passed'] else 'not determined'}**",
            f"- Model ID: `{checks['model_id']}`",
            f"- Source CSV SHA-256: `{checks['source_sha256']}`",
            f"- Model artifact SHA-256: `{checks['model_sha256']}`",
            "- Random split/training seed: `42`; seeded random holdout ranking: `314159`",
            "- Package versions: " + ", ".join(f"`{k}={v}`" for k, v in packages.items()),
            "", "## Checks executed now",
        ]
        lines += [f"- `uv run python scripts/verify_release.py` — ran verification below",
                  f"- `python -m pytest -q` — **{'PASS' if test['passed'] else 'FAIL'}** (exit {test['exit_code']})",
                  f"- `python scripts/smoke_api.py` — **{'PASS' if smoke['passed'] else 'FAIL'}** (exit {smoke['exit_code']})",
                  f"- Cross-report/model/source consistency — **PASS** ({len(checks['checks'])} comparisons)",
                  "", "### pytest output", "```text", test["stdout"] or "(no stdout)",
                  test["stderr"] if not test["passed"] else "", "```",
                  "", "### Actual localhost HTTP output", "```text", smoke["stdout"] or "(no stdout)",
                  smoke["stderr"] if not smoke["passed"] else "", "```",
                  "", "## Pending / deliberately unclaimed",
                  "- Manual Streamlit browser inspection (charts, capacity slider, fictional prediction, provenance): PENDING.",
                  "- Original PDP scope: implemented as descriptive age PDP on development records; independent/manual review of new chart remains pending.",
                  "- Clean machine / independent GitHub Actions run and URL: PENDING until repository is pushed.",
                  "- Dataset attribution and redistribution-rights check: PENDING owner sign-off.",
                  "- Genuine demo screenshot/video and final Upwork publication: PENDING portfolio pass.",
                  "- No real campaign, customer deployment, measured incremental conversion or ROI claim.",
                  "", "## Gates", "- G0-G4: supported by source, dataset, split, API and explanation evidence.",
                  f"- G5 local regression and localhost HTTP: {'PASS' if all_ok else 'FAILED'}; independent CI still pending.",
                  "- G6 polished screenshot/README/case study: draft present, manual screenshot pending.",
                  "- G7 publication and scope approval: PENDING.", ""]
        (REPORT / "acceptance.md").write_text("\n".join(line for line in lines if line is not None), encoding="utf-8")
        print(f"M3 verification: {'LOCAL_CHECKS_PASSED' if all_ok else 'LOCAL_CHECKS_FAILED'}; model ID: {checks['model_id']}")
        print(f"pytest={'PASS' if test['passed'] else 'FAIL'}, localhost HTTP={'PASS' if smoke['passed'] else 'FAIL'}, evidence consistency=PASS")
        print("Remaining: manual review of age PDP, independent CI, rights/release approval")
        print("Evidence: reports/acceptance.md")
        return 0 if all_ok else 1
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        print(f"M3 verification FAILED before regression tests: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
