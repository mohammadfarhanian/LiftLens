# LiftLens — M0 / Days 1–2 starter

**Status: M0 under local verification; NOT engineering verified.** This starter
implements the source/feature contract, frozen split, and data-preparation commands from
`05_LIFTLENS_PLAN_V3(1).md`. It intentionally has **no models, API, dashboard,
or claimed performance numbers**.

## Buyer question

Given a fixed calling capacity, which *historically contacted* bank customers
would a pre-call subscription-propensity model rank highest? This is
retrospective propensity, **not** causal uplift, contact effectiveness, or ROI.

## Dataset

Official [UCI Bank Marketing dataset #222](https://archive.ics.uci.edu/dataset/222/bank+marketing),
`bank-full.csv` (full older version, 45,211 rows expected; license CC BY 4.0).
The audit records the exact locally downloaded data hash and target prevalence.
It excludes `duration` and conservative current-contact metadata.

## Run on Ubuntu

Requirements: Python 3.11–3.13, [`uv`](https://docs.astral.sh/uv/) and internet
access for first install + download.

```bash
cd liftlens
uv lock                   # create lockfile locally (commit it later)
uv sync --frozen
uv run pytest -q          # synthetic unit fixtures; no public-data performance claim
uv run python scripts/audit_data.py
uv run python scripts/prepare_data.py   # profile and freeze membership; requires Day-1 audit
```

If UCI download fails, download the official archive in a browser, extract
`bank.zip` then `bank-full.csv`, and run:

```bash
uv run python scripts/audit_data.py --local-csv /full/path/to/bank-full.csv
```

Expected Day-1 evidence after a successful download:

- `reports/source_ledger.md` — actual row count, positive prevalence, hashes, license and limitations.
- `reports/source_manifest.json` — pinned CSV hash; later audits refuse silent replacement.
- `reports/feature_audit.csv` — all 16 inputs, time availability and inclusion reason.
- `docs/decisions.md` — unresolved approvals and split choice.

**Important:** tests alone prove the policy code behaves as expected, not that
source data has been downloaded or that future training/inference will obey
it. Those integrations will be tested as they are implemented.

## Local-only Git history

After the actual source audit passes, consider starting local Git (do not push):

```bash
git init
git add .
git commit -m "M0: establish source and pre-call feature contract"
```

`data/raw/` is intentionally ignored. Reports and the `uv.lock` belong in Git
once generated. This starter should live in its own repository when published;
you can link to the other portfolio projects from a shared portfolio index.

## Day-2 decision: a retrospective stratified split

`bank-full.csv` has no stable customer ID or complete timestamps. Day-2 freezes
seed-42 stratified **row-level** train/dev/calibration/holdout partitions in
60/20/10/10 proportions, not prospective or customer-disjoint evaluation.
The dataset's reported row order is not enough to independently verify date
boundaries. We do NOT claim this is the best estimate of live campaign results.

The source hash and per-record zero-based row positions identify the split;
`reports/split_assignments.csv` and `reports/split_manifest.json` are checked
on rerun and are never overwritten silently. `prepare_data.py` profiles the
source, then fits a temporary preprocessing transformer **only on training rows**
and transforms dev rows for a schema/safety check; it saves no fitted model.
The final holdout must be used exactly once after model selection is locked.

Day-2 evidence: `reports/data_profile.json`, `split_assignments.csv`,
`split_manifest.json`, and `preprocessing_audit.json`.

Run tests and both audits again after updating the repository. No CatBoost, API,
Streamlit or metrics have been implemented yet.
