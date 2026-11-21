# LiftLens decisions and unresolved approval items

This is a decision ledger, not proof of engineering verification or owner approval.

| ID | Decision / question | Status | Rationale / next action |
|---|---|---|---|
| D-001 | Use official UCI `bank-full.csv` (45,211 rows), not the 10% sample | PROPOSED | Straightforward older full variant with 16 inputs; source/hash to be confirmed on owner's Ubuntu by `scripts/audit_data.py`. |
| D-002 | Prediction moment is immediately before current marketing call | PROPOSED | Exclude `duration` and current-call metadata (`contact`, `day`, `month`, `campaign`); historical attributes allowed conditionally. Confirm final feature policy before training. |
| D-003 | Partition strategy: reproducible stratified row-level random 60/20/10/10 | PROPOSED — verify on Ubuntu | `bank-full.csv` is described as date ordered, but has no full timestamp/customer ID; use fixed-seed stratification to keep positive cases in calibration/holdout. Random partitions mix eras and may include repeated customers, so results are retrospective only, not future-period or customer-disjoint. Freeze exact row IDs and source hash; never use holdout for model choice. |
| D-004 | PDP from original MMD vs V3 reduction to global/local explanations | BLOCKED — OWNER APPROVAL | V3 proposes deferring PDP, which is not owner-approved. Either implement PDP or obtain explicit owner approval for omission before engineering signoff. |
| D-005 | Avoid causal uplift or ROI claims | REQUIRED | Observed historical subscription probabilities and top-k ranking are not incremental contact impact. |

No CI, API, dashboards, empirical metrics, model artifacts or public demonstrations exist in this Day-1 starter.
