# M1 / Day 4 — calibration, retrospective capacity and selection lock

**Status:** implementation patch; the owner's Ubuntu results are authoritative. No final holdout was evaluated in developing this patch.

Run after Day-3 `scripts/train.py` has produced `reports/dev_metrics.json`:

```bash
uv run pytest -q
uv run python scripts/calibrate.py
```

The command refits **only the selected Day-3 family** on the original frozen train rows and verifies its dev PR-AUC. It reads the frozen calibration subset, splits it internally (60% sigmoid-fit / 40% untouched assessment), compares raw vs sigmoid-calibrated **Brier scores on that assessment**, and selects calibration only if the candidate wins by an absolute margin greater than 0.0002. For a selected calibrator, the final serving calibrator is refitted on *all* calibration rows after the decision. Its final refit is **not** independently validated by that same calibration subset. This is a small, cautious design, not a claim of prospective calibration.

The fixed decision policy is *rank all scored prospects, contact the top 10% by score (rounded up), break ties by original row order*. Top-k here describes retrospective concentration of **historical term-deposit subscribers**; the model does not predict the incremental effect of outreach, contact ROI or a real campaign's outcomes. Historical selection bias and potentially repeated customers remain unresolved.

Artifacts created:

- `reports/model_selection_lock.json`: write-once model, probability-calibration and contact-capacity decision, intended to precede final holdout evaluation. Reruns reject changed decisions rather than silently rewriting them.
- `reports/calibration.json`: internal holdout diagnostic for raw vs trial sigmoid probabilities, with class/sample counts and reliability bins.
- `reports/capacity_policy.json`: dev-only capacity curve, prevalence, precision and capture.
- `reports/ranking_curve.png`: genuine retrospective development-set capacity visualization.
- `reports/calibration_reliability.png`: **internal calibration-assessment** reliability view, not an evaluation of the fully refitted calibrator.
- `artifacts/propensity_model.joblib`: locally fitted pipeline and optional calibrator, reloaded and parity-checked against dev predictions. This is an *untrusted-executable pickle format*; only load artifacts produced by your own training run. Keep out of Git until publication policy is decided.

The original frozen assignment manifest is never changed. The source audit rechecks whole-file counts for integrity, but the final holdout is not scored or used to choose the model, calibrator or threshold. A single-pass holdout evaluation is explicitly reserved for M3. Do not treat calibration on historical rows as guaranteed calibration on a new population.

## Review before proceeding

1. Check stdout and `calibration.json` for raw-vs-sigmoid Brier and sample counts.
2. Open the two PNGs and verify they are legible and properly labeled.
3. Confirm no changes were made to `reports/split_assignments.csv` or `reports/split_manifest.json`.
4. Confirm the lock reflects the intended model and top-10% capacity rule.
5. Save a local Git checkpoint; no GitHub publication yet.
