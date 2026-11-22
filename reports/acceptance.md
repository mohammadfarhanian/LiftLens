# LiftLens — M3 local engineering acceptance evidence

- Verification run (UTC): 2026-11-22T14:50:31.627608+00:00
- Automation state: **LOCAL_CHECKS_PASSED**
- **NOT** ENGINEERING_VERIFIED or PORTFOLIO_READY: manual demo, scope approval, independent CI and rights review remain open.
- OS: `Linux-7.0.0-43-generic-x86_64-with-glibc2.43`
- Python: `3.13.16`
- uv: `uv 0.13.4 (x86_64-unknown-linux-gnu)`
- Git HEAD **at verification time** (not proof of a clean tree): `164cacafce1a233bd6ea06cfc41af16347f0d8a3`
- Git worktree at verification time: **DIRTY / uncommitted files present**
- Model ID: `d92ec11403409711`
- Source CSV SHA-256: `d1513ec63b385506f7cfce9f2c5caa9fe99e7ba4e8c3fa264b3aaf0f849ed32d`
- Model artifact SHA-256: `07ce37ba2941d783ba7e82ef547fba8857ba0d5ffb804f611334010c53108cdf`
- Random split/training seed: `42`; seeded random holdout ranking: `314159`
- Package versions: `numpy=2.5.5`, `pandas=2.3.3`, `scikit-learn=1.9.1`, `catboost=1.2.10`, `fastapi=0.165.0`, `streamlit=1.67.0`, `pytest=9.2.0`

## Checks executed now
- `uv run python scripts/verify_release.py` — ran verification below
- `python -m pytest -q` — **PASS** (exit 0)
- `python scripts/smoke_api.py` — **PASS** (exit 0)
- Cross-report/model/source consistency — **PASS** (9 comparisons)

### pytest output
```text
........................................................................ [ 94%]
....                                                                     [100%]
=============================== warnings summary ===============================
.venv/lib/python3.13/site-packages/fastapi/testclient.py:1
  /home/mohammad/mohammad/liftlens/.venv/lib/python3.13/site-packages/fastapi/testclient.py:1: StarletteDeprecationWarning: Using `httpx` with `starlette.testclient` is deprecated; install `httpx2` instead.
    from starlette.testclient import TestClient as TestClient  # noqa

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
76 passed, 1 warning in 1.67s

```

### Actual localhost HTTP output
```text
Actual HTTP smoke: PASS; model ID: d92ec11403409711
/health=200, /predict=200, /batch=200; batch parity=PASS; 7 negative cases=422
Evidence: reports/http_smoke.json

```

## Pending / deliberately unclaimed
- Manual Streamlit browser inspection (charts, capacity slider, fictional prediction, provenance): PENDING.
- Original PDP scope: implemented as descriptive age PDP on development records; independent/manual review of new chart remains pending.
- Clean machine / independent GitHub Actions run and URL: PENDING until repository is pushed.
- Dataset attribution and redistribution-rights check: PENDING owner sign-off.
- Genuine demo screenshot/video and final Upwork publication: PENDING portfolio pass.
- No real campaign, customer deployment, measured incremental conversion or ROI claim.

## Gates
- G0-G4: supported by source, dataset, split, API and explanation evidence.
- G5 local regression and localhost HTTP: PASS; independent CI still pending.
- G6 polished screenshot/README/case study: draft present, manual screenshot pending.
- G7 publication and scope approval: PENDING.
