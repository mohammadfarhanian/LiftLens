# M1 / Day 3: development-only model comparison

Status: implementation patch, **not** verified on the owner's real UCI data yet.

Run from the existing `liftlens/` project directory **after** Days 1 and 2 passed:

```bash
uv lock
uv sync --frozen
uv run pytest -q
uv run python scripts/train.py
```

Outputs: `reports/dev_metrics.json`, standard output with dev-only model metrics. No model file is saved, no final holdout prediction is made, and no calibration is fit. Report includes source SHA-256, split counts, approved features, parameter settings, a preliminary candidate decision and limitations.

Three comparators: seeded uniform random-ranking baseline (not fitted); an sklearn Logistic Regression pipeline; and one CatBoost classifier through the **same sklearn feature preprocessor**. These are the only candidates in this step. The fixed illustrative capacity is 10% of the dev partition, rounded up. The primary selection metric is **average precision** (a particular summary of the precision–recall curve, often called PR-AUC). AUROC, Brier, precision@k, capture@k and lift@k are supporting evidence. No numeric claim is made until the owner runs it.

**Interpretation:** Top-k lift measures concentration of *historical* positive subscriptions relative to this dataset's prevalence. It is not marketing uplift or measured incremental benefit. The dataset and stratified split do not support prospective or customer-disjoint claims. The dev choice and capacity policy remain preliminary; Day 4 assesses calibration and locks the model/capacity rule before any test use.

Note: the classifier's raw `predict_proba` is *not calibrated* in Day 3; do not present it as a trustworthy probability yet. If model fit fails on your environment, share the exact traceback and Python/package versions rather than silently replacing/skipping CatBoost.
