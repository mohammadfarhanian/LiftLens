# LiftLens Day-1 source ledger

- Official source: https://archive.ics.uci.edu/dataset/222/bank+marketing
- Download URL: https://archive.ics.uci.edu/static/public/222/bank+marketing.zip
- Selected variant: `bank-full.csv` (older full dataset, not a 10% sample)
- Source detail: official UCI download: bank.zip -> bank-full.csv
- Source archive SHA-256: `e0bf5f5de5b846e2f18e9d90606637267d46dfa260e0f17bb12e605db5efbeb4`
- Raw CSV SHA-256: `d1513ec63b385506f7cfce9f2c5caa9fe99e7ba4e8c3fa264b3aaf0f849ed32d`
- Verified locally at (UTC): 2026-11-21T17:30:48+00:00
- Rows: 45,211; columns including target: 17
- Target `y`: yes=5,289, no=39,922
- Observed positive prevalence: 11.6985%
- Dataset license: Creative Commons Attribution 4.0 International (CC BY 4.0), per UCI page.
- Approved pre-call features (provisional operational assumption): age, job, marital, education, default, balance, housing, loan, pdays, previous, poutcome
- Excluded features: contact, day, month, duration, campaign

## Interpretation limits

UCI describes this variant as ordered by date, but the file does not include a
complete timestamp or stable customer ID. Day 2 must explicitly choose and
freeze the split; no prospective or customer-disjoint claim is justified yet.

UCI documents `duration` as unavailable before a call. Current-call metadata
(`contact`, `day`, `month`, `campaign`) are also excluded conservatively.
History fields are usable only if the bank could access them before outreach.

The dataset describes historical contacted records, not a randomized treatment
study. Propensity/ranking results must not be presented as causal uplift or ROI.
