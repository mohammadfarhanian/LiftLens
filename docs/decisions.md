# LiftLens — decisions and release gate ledger

This ledger distinguishes **executed local work** from CI, publication and owner approval. Based on the owner's Ubuntu terminal output from 2026-11-21, not on synthetic test fixtures.

| ID | Decision / evidence | Status | Notes and remaining action |
|---|---|---|---|
| D-001 | Official UCI `bank-full.csv`, 45,211 rows, SHA-256 `d1513ec63b385506f7cfce9f2c5caa9fe99e7ba4e8c3fa264b3aaf0f849ed32d` | LOCAL_VERIFIED | Source audited on Ubuntu; CC BY 4.0 attribution retained; final redistribution/rights decision still belongs to owner. |
| D-002 | Prediction immediately before call; 11 approved inputs and excluded `duration`, `contact`, `day`, `month`, `campaign` | LOCAL_VERIFIED | Feature audit and 422 rejection checks executed; bank-specific operational availability remains hypothetical. |
| D-003 | Reproducible 60/20/10/10 stratified row-level split | LOCAL_VERIFIED | Split identity frozen; NOT time-forward/customer-disjoint. 4,522-row holdout untouched until the locked M3 evaluation. |
| D-004 | Original PDP scope | CODE_IMPLEMENTED; UBUNTU_VERIFICATION_PENDING | A small age partial-dependence report uses the saved scorer and development rows only. Run `uv run python scripts/pdp.py`; inspect chart. No omission approval is necessary if verified. |
| D-005 | Global/local SHAP explanations | LOCAL_VERIFIED | Reconstructed raw margin with near-zero error on owner's model; not causal. |
| D-006 | Pre-holdout CatBoost selection and unchanged raw probabilities | LOCAL_VERIFIED | Selected by development PR-AUC; sigmoid Brier gain below predeclared threshold. |
| D-007 | Final holdout outcome (CatBoost PR-AUC 0.4129; AUROC 0.7358; Brier 0.0860; top 10% precision 47.24%) | LOCAL_VERIFIED | Retrospective only; no recalibration or reselection based on holdout. Constant-dummy top-k is a tie artifact and must not be cited as a ranking baseline. |
| D-008 | FastAPI `/health`, `/predict`, `/batch` and Streamlit | LOCAL_VERIFIED | 74/74 original tests and real localhost smoke passed on Ubuntu; owner separately reported Streamlit browser working. Review additions require a new local test run. |
| D-009 | Independent GitHub Actions public-dataset reproduction | PENDING | Manual `workflow_dispatch` job is provided; must actually run and retain URL/evidence after publishing. Push/PR job alone tests synthetic fixtures. |
| D-010 | Public publication and demo rights | PENDING | Owner to approve published claims/attribution, real screenshot/video and release. |

## Caveats affecting interpretation

- The data represent previously selected/contacted records; ranking does **not** prove who benefits from an additional call.
- A row-random split can overestimate temporal/customer generalization. There is no supported time-forward or customer-disjoint claim.
- The constant-score dummy's top-k positive count depends entirely on tie order; compare *ranking* with seeded random ordering and the logistic baseline instead.
- A PDP changing age alone may generate unrealistic combinations. It describes model sensitivity, not an effect of aging or an intervention.
- Automated acceptance previously reported `LOCAL_CHECKS_PASSED`, not independent CI or public release readiness.
