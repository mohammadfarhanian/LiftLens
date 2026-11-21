# LiftLens — portfolio case study DRAFT (not approved for publication)

## Client problem
A marketing manager has limited call capacity and wants to review which historical prospects a subscription-propensity model would rank highest.

## What was built
A reproducible UCI Bank Marketing classifier with an explicit pre-contact feature policy, a frozen retrospective stratified split, Logistic Regression and CatBoost candidates, separate calibration assessment, local/global explanation, one saved scorer, FastAPI and Streamlit.

## Verification results (local; retrospective holdout)
- Dataset: UCI Bank Marketing `bank-full.csv` (older full variant); source SHA-256: `d1513ec63b385506f7cfce9f2c5caa9fe99e7ba4e8c3fa264b3aaf0f849ed32d`.
- Locked model: **catboost** (`d92ec11403409711`), calibration: **none**.
- Holdout: **4,522** rows, **529** positives.
- Locked model: **PR-AUC 0.4129**, **AUROC 0.7358**, **Brier 0.0860**.
- Logistic comparator: PR-AUC 0.3679.
- Predeclared 10% capacity: **k=453**, observed precision **47.2%**, retrospective lift **4.04×**.

## Demo checklist (real footage only; not completed)
1. Feature eligibility audit: show banned `duration` and conservative exclusions.
2. Compare development PR-AUC and separate calibration decision; explain noncausal top-k meaning.
3. Show the global SHAP chart and fictional individual explanation.
4. Score the same fictional input through `/predict` and `/batch`, and send an invalid `duration` request (422).
5. Explain limitations and show the actual holdout report. Capture genuine screenshots and 90–120s screen recording after owner approval.

## Limitations and status
This is a historical response-propensity model, not an uplift estimator. The row-level randomized holdout does not establish generalization to future campaigns or new individuals. No production CRM, actual customers, causal ROI, or deployment is claimed. Public release is **PENDING** source-license/attribution review, PDP scope decision, independent reproducibility/CI, screenshot and owner sign-off.
