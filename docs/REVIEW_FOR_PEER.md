# LiftLens — independent peer-review handoff

**State:** local implementation and original acceptance checks executed on owner's Ubuntu; source-only release review patch applied next. **Public release/independent CI still pending.** This document is not a certification.

## What the reviewer is looking at

A Python project that estimates **historical bank term-deposit subscription propensity** on UCI Bank Marketing `bank-full.csv`, with strict prediction-time feature eligibility, frozen retrospective splits, Logistic Regression/CatBoost comparison, a saved CatBoost scorer, probability-calibration assessment, SHAP and descriptive age PDP, FastAPI single/batch endpoints, and a Streamlit demonstration. It **does not** estimate causal uplift or campaign ROI.

**Buyer scenario:** a marketing manager has limited outreach capacity and wants to understand how a model would rank previously contacted records. The dashboard's capacity curves are retrospective labelled-cohort results, not evidence of improved campaign outcomes.

## Genuine local evidence reported by owner (2026-11-21)

- Dataset: UCI `bank-full.csv`, 45,211 records / 5,289 subscribers; CSV SHA-256 `d1513ec63b385506f7cfce9f2c5caa9fe99e7ba4e8c3fa264b3aaf0f849ed32d`.
- Frozen splits: train 27,126; dev 9,042; calibration 4,521; holdout 4,522. These are **row-random, stratified** splits, not chronological or customer-disjoint.
- Model selection locked **before holdout**. Saved model ID `d92ec11403409711`; CatBoost raw probability scores selected after a negligible sigmoid Brier difference on the calibration assessment.
- Final holdout: 529 subscriptions, CatBoost PR-AUC **0.4129**, AUROC **0.7358**, Brier **0.0860**. At the predeclared top-10% capacity (453 records), 214 historical positives, precision **47.24%**, retrospective lift **4.038x**.
- Logistic holdout PR-AUC **0.3679**, AUROC **0.7204**, Brier **0.0886**; 182 positives in top 453.
- Owner executed **74 passing tests**, the actual localhost HTTP smoke (three successful endpoints, seven 422 cases, batch parity), explanation reconstruction, and reported the dashboard working in a browser.
- New release-review additions: **76 tests passed on reconstructed source/synthetic fixtures here**, plus a synthetic end-to-end PDP and acceptance run. The updated tests and PDP have **not yet been executed against the owner's real Ubuntu artifact**.

Evidence files in the full repository: `reports/holdout_metrics.json`, `reports/model_selection_lock.json`, `reports/explanation_manifest.json`, `reports/http_smoke.json`, `reports/acceptance.md`, and `docs/model_card.md`. The PDFs/screenshots/videos for public marketing are not included or verified.

## What was corrected during final review

1. Updated `docs/decisions.md` so it no longer says the already-built model, API, tests and dashboard do not exist.
2. Clarified that the constant dummy baseline's `top_k` counts are a **tie-order artifact**: all probabilities are equal. Its PR-AUC/Brier remain useful references, but compare ranking using the seeded random and logistic baselines. **No locked holdout result was changed post hoc.**
3. Added one small, development-only **age partial-dependence explanation**, using `PropensityScorer.predict()` (the same served model as API/UI), with a manifest bound to model/source checksum and noncausal caveats. This implements the original PDP item without introducing a new model.
4. Added `.gitignore` protections for model artifacts, raw data and common local secrets; remember that ignore rules do not untrack files already committed.
5. Added an **opt-in** GitHub Actions `workflow_dispatch` that reruns the public-data pipeline and produces independent evidence. Push/PR still run synthetic-fixture tests only; CI status cannot be claimed until a run has actually succeeded.
6. The dashboard shows the optional PDP in an expander and rejects a manifest tied to another saved model.

## How to independently reproduce on Ubuntu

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

- The UCI download requires network access. `uv.lock` must be present in the shared repository; it was created and verified on the owner's Ubuntu, not produced by the review patch.
- The repository intentionally does **not** redistribute `data/raw/` or `artifacts/propensity_model.joblib`. A clean reviewer needs to rebuild the model locally using these commands. **Never load an unfamiliar joblib/pickle artifact from an untrusted sender.**
- The machine-generated `reports/acceptance.md` is local evidence; CI only proves full-data reproducibility when the manual `workflow_dispatch` actually executes successfully, and the run URL is retained.

## What to challenge in your review

- **Timing and leakage:** do all 11 input fields exist before a real call? History fields (`pdays`, `previous`, `poutcome`) require genuine access to a prior campaign's records; the project has no real CRM validation.
- **Selection and duplicates:** row-random splits mix eras and may place the same customer in different folds. The underlying dataset lacks stable customer IDs; check `reports/data_profile.json` and do not call this a prospective generalization result.
- **Ranking vs causality:** all rows were already exposed to bank marketing. Precision@k and lift are retrospective concentration measures, not incremental response to outreach or financial return.
- **Calibration:** the chosen raw model has a Brier advantage over the reported logistic baseline, but that does not prove perfect calibration for another population.
- **Explainability:** native CatBoost SHAP contributions add to raw log-odds, not percentage-point effects; the age PDP varies one feature while others are fixed, potentially creating unrealistic records.
- **API and deployment:** `/predict` rejects `duration`, `/batch` is capped at 25, and API/UI share one saved scorer. It is **local demo infrastructure only**: no authentication, customer privacy integration, rate limiting or security audit for public exposure.
- **Reproducibility and rights:** verify lockfile, UCI attribution/CC BY 4.0, exact hashes, generated reports, and a genuine GitHub Actions full-data run before making public portfolio claims.

## Review decision and remaining gates

**Current recommendation:** suitable as a **local, test-backed portfolio prototype for external code review** once the owner reruns the new release patch and commits it. Not yet verified for public production use or for independent publication.

Still open: owner Ubuntu run of 76+ tests and the age PDP, visual PDP check, reviewer feedback, a clean-checkout/independent CI URL, dataset-attribution release check, approved claims, and genuine screenshot/video. No made-up client, ROI, fairness or production deployment claim is permitted.
