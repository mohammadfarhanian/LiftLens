# LiftLens model card — development-stage draft

**Status:** Engineering in progress; **not** independently validated, deployed, or portfolio-approved. **Final holdout: evaluated; see appendix below.**

## Intended decision and explicit non-uses

The scorer estimates **historical term-deposit subscription propensity** for a prospective customer *immediately before a marketing call*. At a fixed 10% contact capacity, it can rank a retrospective labelled cohort. It **does not** estimate causal uplift from contact, expected ROI, fairness compliance, loan eligibility, churn, or a guaranteed future response rate. It is not a deployed marketing system.

## Data and provenance

- Source: [UCI Bank Marketing, older full `bank-full.csv` variant](https://archive.ics.uci.edu/dataset/222/bank+marketing). Dataset use requires source attribution and CC BY 4.0 license review before publication.
- Raw CSV SHA-256: `d1513ec63b385506f7cfce9f2c5caa9fe99e7ba4e8c3fa264b3aaf0f849ed32d`.
- Frozen split-membership SHA-256: `bd2f541fb2b177309557153c438fc7c9a7e2f51c183e55d7623b5f674d882860`.
- Partition: stratified random row split (train 27,126, development 9,042, calibration 4,521, untouched final holdout 4,522).
- No verified timestamps/customer IDs: row-random retrospective scores may be optimistic for future outreach, and individual customers may recur across partitions.

## Features and leakage boundary

Allowed pre-contact inputs (11): `age`, `job`, `marital`, `education`, `default`, `balance`, `housing`, `loan`, `pdays`, `previous`, `poutcome`.
Excluded current-contact/post-contact features: `contact`, `day`, `month`, `duration`, `campaign`. `duration` is a direct leakage risk. Historical fields (`pdays`, `previous`, `poutcome`) are allowed only if available in a real CRM *before* outreach. The model must never accept unknown extra keys.

## Model and development evidence (NOT final performance)

- Selected family: **catboost**; model ID `d92ec11403409711`; locked before holdout.
- Calibration choice: **none**; raw calibration-assessment Brier **0.08826** vs trial sigmoid **0.08825**. A tiny apparent improvement did not meet the predeclared threshold; do not call probabilities fully calibrated.
- Selected development PR-AUC **0.4005**, AUROC **0.7506**, Brier **0.0863**. Logistic baseline development PR-AUC **0.3652**. Positive prevalence **11.70%**, n=9,042.
- Locked top-10% development capacity: k=905, precision **0.456**, lift **3.900** relative to historical prevalence. Lift means *concentration of historical subscribers*, not incremental gain from an intervention.
- Final holdout metrics appear in the appendix below; no claims about unseen future customers or real operational impact.

## Explanation contract

- Method: `catboost_native_tree_shap`, derived from **the saved model and fitted preprocessing**. One-hot category contributions are summed into the 11 raw fields.
- Global plot: average absolute contribution on **160** randomly sampled development records, independent of their labels. Local plot: a **fully invented** prospect, not a customer example.
- Additive contributions reconstruct the model's **raw log-odds**, not probability percentage-point differences. These associations are not causal explanations. If calibration were used, the probability mapping would be downstream of the raw-margin explanation.

## Descriptive development slices (not fairness certification)

| Segment | Rows | Positives | Observed rate | Brier |
|---|---:|---:|---:|---:|
| housing=yes | 4997 | 371 | 0.074 | 0.0641 |
| housing=no | 4045 | 687 | 0.170 | 0.1138 |

Subgroup differences may reflect dataset and selection bias. Sample sizes and missing segments matter; do not interpret these checks as a validated fairness assessment.

## Limitations and intended validation

Historical selection of whom the bank called makes counterfactual contact gains unidentifiable. Pre-call feature freshness, label quality, subgroup stability and domain shift are unverified. Publishing needs a genuine held-out evaluation, functioning validated API and Streamlit demo, genuine screenshots, source-rights review, owner sign-off and independent reproducibility. Local model artifacts contain executable Python serialization; only load artifacts generated and trusted locally.

<!-- BEGIN VERIFIED FINAL HOLDOUT -->
## Final retrospective holdout evaluation (executed locally)

- Model ID: `d92ec11403409711`; frozen source and split verified.
- Holdout: **4,522** historical records, **529** subscriptions (11.70% prevalence).
- Saved model: PR-AUC **0.4129**, AUROC **0.7358**, Brier **0.0860**.
- Logistic train-only comparator: PR-AUC **0.3679**, AUROC **0.7204**, Brier **0.0886**.
- Fixed top-10% holdout capacity: k=453, precision **0.472**, retrospective lift **4.038×**.
- Baselines and complete precision/lift counts: `reports/holdout_metrics.json`.

**Limits:** Holdout here is only row-disjoint; no verified customer-disjoint or forward-time split. Subscription prevalence and lift are retrospective correlations, **not** measured incremental call impact, campaign ROI, or demonstrated future production performance. Owner approval, UI manual inspection and independent CI evidence remain separate gates.
<!-- END VERIFIED FINAL HOLDOUT -->
