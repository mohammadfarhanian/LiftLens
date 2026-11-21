# M2 / Day 5 — Explanation & model-card runbook

## Preconditions

- Frozen UCI source and splits from M0.
- Development-only CatBoost/logistic candidate comparison from Day 3.
- Day-4 write-once `reports/model_selection_lock.json` and locally saved model
  `artifacts/propensity_model.joblib`. Do not load a model pickle from the web.

## Run

```bash
uv run pytest -q
uv run python scripts/explain.py
```

The command reads the saved pipeline, verifies source/split hashes and model ID,
uses CatBoost's **native Tree SHAP** on transformed development X (or an exact
linear log-odds fallback for logistic), groups one-hot contributions into 11
approved source fields, and numerically checks that the contributions plus
baseline equal the fitted classifier's raw log-odds output. It uses **160**
deterministically sampled development records for global importance and **one
fully fictional prospect** for local explanation.

## Generated evidence (not present until local execution)

- `reports/explanation_manifest.json`: method, model ID, source/split hashes,
  globally aggregated feature impacts, fictional local contributions, additive
  residual, diagnostic development housing slices and caveats.
- `reports/global_explanation.png`: mean absolute grouped attribution.
- `reports/local_explanation.png`: raw-margin contributions for invented input.
- `docs/model_card.md`: generated draft with actual development metrics,
  calibration comparison, source, intended use and limitations.

**Interpretation:** SHAP is in raw log-odds units, not percentage-point changes.
Changing a feature is not proven to cause a change in actual subscription.
No final holdout labels are read by this script. No actual marketing outcome,
causal uplift, deployed API or verified fairness performance is claimed.

**Open issue:** Decision D-004 in `docs/decisions.md` remains owner-blocked:
the original MMD listed PDP. V3 proposed deferring it, but owner approval is
not implied by this patch.
