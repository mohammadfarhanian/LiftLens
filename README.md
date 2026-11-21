# LiftLens — explainable marketing propensity and decision API

**Portfolio case study under local verification.** LiftLens estimates the historical probability of subscription to a term deposit for previously contacted bank customers and ranks a retrospective labelled cohort at a fixed call capacity. It **does not** estimate the incremental effect of contacting a prospect, actual ROI, or guaranteed future conversions.

## Client question

With a fixed number of calls, which prospects would a historical response-propensity model prioritize, how reliable are its probabilities, and what model evidence supports its scores?

## What it contains

- An explicit prediction-moment/feature-eligibility contract: 11 conservative pre-contact features, never `duration` or the current-call metadata.
- A pinned [UCI Bank Marketing `bank-full.csv` variant](https://archive.ics.uci.edu/dataset/222/bank+marketing), SHA-256 audit, 60/20/10/10 frozen stratified row split and a fitted-training-only preprocessing pipeline.
- A random/dummy baseline, Logistic Regression, and one CatBoost candidate, evaluated with PR-AUC, AUROC, Brier, and precision/lift at the locked top-10% rule.
- A separate calibration assessment; a locked saved scorer and reproducible local/global native CatBoost SHAP (or a disclosed exact linear fallback for logistic).
- FastAPI `/health`, `/predict`, `/batch` with strict validated fictional input and bounded batch; one decision-focused Streamlit page.
- A **single held-out retrospective evaluation** run after the model-selection lock and source/split checks; the command writes the real observed results to `reports/holdout_metrics.json` and appends them to the model card.

## Fast local reproduction (Ubuntu)

Requirements: Python 3.11–3.13, [uv](https://docs.astral.sh/uv/). First run needs network access to install dependencies and obtain the official dataset. `uv.lock` is committed for reproducibility; raw customer records and local model serialization are not distributed.

```bash
uv sync --frozen
uv run pytest -q
uv run python scripts/audit_data.py
uv run python scripts/prepare_data.py
uv run python scripts/train.py
uv run python scripts/calibrate.py
uv run python scripts/explain.py
uv run python scripts/pdp.py
uv run python scripts/smoke_api.py
uv run python scripts/evaluate.py --split holdout
uv run python scripts/verify_release.py
uv run streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

If the official dataset was audited and the frozen model lock already exists, **do not reset or regenerate the split**; the integrity checks protect existing artifacts. The holdout evaluation refuses to overwrite a different earlier result. The model cannot be reselected on holdout evidence.

The results and reproducibility report appear in `reports/holdout_metrics.json`, `reports/acceptance.md`, and `docs/model_card.md`. The draft portfolio text is `docs/case_study.md`. The `tests/` suite uses **synthetic test fixtures**, and GitHub Actions—once pushed—tests only fixtures; neither independently reproduces full-dataset metrics without the audited UCI run.

## API and app

Run the API with `uv run uvicorn liftlens.api:app --host 127.0.0.1 --port 8765`. `/predict` accepts exactly the 11 feature fields; extra `duration` returns HTTP 422. `/batch` accepts 1–25 prospects. Use `tests/fixtures/valid_prospect.json` as a **fictional** example; do not supply private bank data to a public demo. `uv run python scripts/smoke_api.py` starts its own temporary localhost service and tests valid/negative cases.

## Evidence / limitations

Outputs are from a retrospective row-random split (not customer-disjoint, not chronological). The original bank's contact-selection process creates selection bias. Model explanations are associations on the model's raw log-odds scale, not causal effects. A real production setting would require reliable CRM feature availability, external temporal validation, permissions/privacy review, live outcome monitoring and customer consent/contract controls.

Project is **not publicly release-approved** until the owner reviews dataset usage/attribution, approves the PDP scope decision in `docs/decisions.md` (or implements PDP), verifies a genuine browser demonstration, and obtains independent CI evidence after GitHub publication. No actual client engagement or deployed marketing campaign is claimed.

## Peer review / portfolio release (added after local verification)

A review of the implementation and limitations is in [`docs/REVIEW_FOR_PEER.md`](docs/REVIEW_FOR_PEER.md). The age partial-dependence plot (`uv run python scripts/pdp.py`) is a descriptive explanation of the **same** saved scorer, on development rows only. It is not a causal intervention. The original PDP scope item is therefore implemented rather than silently dropped.

**Do not interpret the constant-probability dummy's `top_k` values in `reports/holdout_metrics.json` as an actual ranking baseline.** All its probabilities are tied, so the selected rows depend on CSV row order. Its PR-AUC/Brier are valid references; for top-k use the seeded random ranking and Logistic Regression. The locked holdout results are preserved as originally generated, not recomputed or revised post hoc.

Dataset attribution: [UCI Bank Marketing, dataset 222](https://archive.ics.uci.edu/dataset/222/bank+marketing), distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the repository's source ledger for exact variant and checksum. No raw dataset or locally serialized joblib model should be included in a peer-review ZIP.

The CI workflow supports a **manual independent full-data reproduction** via GitHub Actions `workflow_dispatch` after publication. Ordinary push/PR runs exercise synthetic unit fixtures only; a workflow file is not proof of a successful CI run.
