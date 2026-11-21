# LiftLens Day 6 — local serving and single-page demo

**State:** Incremental implementation. Do not claim final-holdout evidence, deployment, privacy compliance or portfolio readiness. All samples in this demo are fictional.

After running Day 1–5 scripts against the same pinned source and model lock:

```bash
cd ~/mohammad/liftlens
uv lock
uv sync --frozen
uv run pytest -q
uv run python scripts/smoke_api.py
uv run streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

Visit `http://127.0.0.1:8501` for the single-page demonstration. To run the API manually, use a **second terminal**:

```bash
cd ~/mohammad/liftlens
uv run uvicorn liftlens.api:app --host 127.0.0.1 --port 8765
```

Then `http://127.0.0.1:8765/docs` displays schema. The interface consists of `GET /health`, `POST /predict`, and `POST /batch`. `/batch` takes `{"prospects": [<one to 25 complete records>]}`. All 11 fields are required; unknown or post-call fields (including `duration`) produce HTTP 422. Unsupported categories, invalid numeric values and malformed requests also produce 422. No input records are persisted by API code; avoid sending real customer data to a localhost demo. Server libraries may produce infrastructure logs.

The HTTP smoke script starts its own short-lived localhost server, exercises all three routes including invalid inputs, checks batch/single parity, and writes `reports/http_smoke.json` on PASS only. Unit tests use synthetic estimators, not public dataset metrics; this smoke runs against the already saved local model.

**Evidence boundary:** The dashboard's charts come from Day 3–5 development and calibration reports. It shows no holdout numbers. The global plot is from a sampled development subset; local explanations use CatBoost's native contributions or explicitly labelled linear fallback, on raw log-odds. Model loaded via trusted local `joblib` only (pickle; never accept untrusted uploads).

**Before the later portfolio publication gate:** physically open and inspect the dashboard, collect a genuine screenshot (do not invent one), then complete Day 7 final holdout and independent reproducibility/CI checks. MMD PDP omission still requires owner approval or an explicit implementation.

The scorer also checks the actual model-file SHA-256 against the Day-5 explanation manifest. If you rerun training/calibration, rerun `scripts/explain.py` to refresh evidence before serving the updated artifact.

### Manual request (optional)

With the API running in another terminal:

```bash
curl -fsS http://127.0.0.1:8765/health
curl -sS -X POST http://127.0.0.1:8765/predict -H 'Content-Type: application/json' \
  --data-binary @tests/fixtures/valid_prospect.json
curl -sS -o /tmp/liftlens-invalid-response.json -w '%{http_code}\n' \
  -X POST http://127.0.0.1:8765/predict -H 'Content-Type: application/json' \
  -d '{"age":39,"job":"technician","marital":"married","education":"secondary","default":"no","balance":1400,"housing":"yes","loan":"no","pdays":-1,"previous":0,"poutcome":"unknown","duration":200}'
```

Expected invalid `duration` status: **422**, not 200. Expected valid status: **200**.
