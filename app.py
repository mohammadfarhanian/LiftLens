"""LiftLens single-page decision demo. Run: uv run streamlit run app.py.

Shows only development/calibration evidence, plus an explicitly fictional live
prospect scored using the SAME saved PropensityScorer used by FastAPI.
"""

from __future__ import annotations

import json
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

from liftlens.api import Prospect
from liftlens.explain import FICTIONAL_PROSPECT
from liftlens.scorer import PropensityScorer

ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "reports"


@st.cache_resource
def get_scorer() -> PropensityScorer:
    return PropensityScorer.load(ROOT)


def read_report(filename: str) -> dict:
    return json.loads((REPORT / filename).read_text(encoding="utf-8"))


def load_dashboard_evidence(model_id: str) -> tuple[dict, dict, dict, dict]:
    dev = read_report("dev_metrics.json")
    ranking = read_report("capacity_policy.json")
    calibration = read_report("calibration.json")
    explanation = read_report("explanation_manifest.json")
    if not (ranking["model_id"] == calibration["model_id"] == explanation["model_id"] == model_id):
        raise ValueError("Dashboard reports do not match the saved selected model")
    if dev["preliminary_choice"] != ranking["model_family"]:
        raise ValueError("Dashboard development comparison and selected model disagree")
    if dev["data_source_sha256"] != explanation["source_sha256"]:
        raise ValueError("Dashboard report source checksum mismatch")
    return dev, ranking, calibration, explanation


def capacity_plot(curve: list[dict], selected_capacity: int) -> go.Figure:
    fractions = [round(100 * point["capacity_fraction"]) for point in curve]
    capture = [100 * point["positive_capture_rate"] if point["positive_capture_rate"] is not None else 0
               for point in curve]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 100], y=[0, 100], name="Random expectation",
                             line=dict(dash="dash", color="#94a3b8")))
    fig.add_trace(go.Scatter(x=fractions, y=capture, mode="lines+markers",
                             name="Saved model — development", line=dict(color="#1976d2", width=3)))
    fig.add_vline(x=selected_capacity, line_dash="dot", line_color="#0f172a")
    fig.update_layout(height=310, margin=dict(l=0, r=0, t=12, b=0),
                      xaxis_title="Retrospective cohort capacity (%)",
                      yaxis_title="Historical subscriptions captured (%)",
                      xaxis=dict(range=[0, 100]), yaxis=dict(range=[0, 100]),
                      legend=dict(orientation="h", y=1.25))
    return fig


def calibration_plot(report: dict) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect calibration",
                             line=dict(dash="dash", color="#94a3b8")))
    for label, key, color in (
        ("Raw", "raw_assessment_reliability_bins", "#1976d2"),
        ("Trial sigmoid", "candidate_assessment_reliability_bins", "#d97706"),
    ):
        bins = [row for row in report[key] if row["count"]]
        fig.add_trace(go.Scatter(x=[row["mean_prediction"] for row in bins],
                                 y=[row["observed_rate"] for row in bins],
                                 mode="lines+markers", name=label, line=dict(color=color)))
    fig.update_layout(height=300, margin=dict(l=0, r=0, t=8, b=0),
                      xaxis_title="Mean predicted probability", yaxis_title="Observed frequency",
                      xaxis=dict(range=[0, 1]), yaxis=dict(range=[0, 1]),
                      legend=dict(orientation="h", y=1.3))
    return fig


def fictional_form() -> tuple[dict, bool]:
    """A bounded fiction-only demo, not a CRM/customer data-entry form."""
    st.subheader("Score a fictional prospect")
    st.caption("Use fictional values only. Do not enter real customer or bank records.")
    with st.form("fictional_prospect"):
        c1, c2, c3 = st.columns(3)
        with c1:
            age = st.number_input("Age", min_value=18, max_value=120,
                                  value=FICTIONAL_PROSPECT["age"], step=1)
            job = st.selectbox("Job", list(Prospect.model_fields["job"].annotation.__args__),
                               index=list(Prospect.model_fields["job"].annotation.__args__).index(FICTIONAL_PROSPECT["job"]))
            marital = st.selectbox("Marital status", ["married", "single", "divorced"])
            education = st.selectbox("Education", ["secondary", "tertiary", "primary", "unknown"])
        with c2:
            balance = st.number_input("Annual average balance", min_value=-1_000_000,
                                      max_value=10_000_000, value=FICTIONAL_PROSPECT["balance"], step=100)
            default = st.selectbox("Credit in default", ["no", "yes"])
            housing = st.selectbox("Housing loan", ["yes", "no"])
            loan = st.selectbox("Personal loan", ["no", "yes"])
        with c3:
            pdays = st.number_input("Days since prior-campaign contact (-1 = none)",
                                    min_value=-1, max_value=10_000, value=-1, step=1)
            previous = st.number_input("Previous-campaign contacts", min_value=0,
                                       max_value=10_000, value=0, step=1)
            poutcome = st.selectbox("Previous-campaign outcome", ["unknown", "failure", "other", "success"])
        submitted = st.form_submit_button("Predict subscription propensity")
    record = dict(age=int(age), job=job, marital=marital, education=education,
                  default=default, balance=int(balance), housing=housing, loan=loan,
                  pdays=int(pdays), previous=int(previous), poutcome=poutcome)
    return record, submitted


def main():
    st.set_page_config(page_title="LiftLens | Explainable Propensity", page_icon="🔎", layout="wide")
    st.title("LiftLens")
    st.markdown("**Term-deposit propensity · retrospective decision demo**")
    st.caption("Public UCI Bank Marketing data. Historical subscription propensity is not causal uplift, ROI, or a deployed campaign.")
    try:
        scorer = get_scorer()
        dev, ranking, calibration, explanation = load_dashboard_evidence(scorer.model_id)
    except (OSError, ValueError, KeyError) as exc:
        st.error(f"Local model/reports unavailable or inconsistent: {exc}")
        st.info("Run scripts/audit_data.py, scripts/prepare_data.py, scripts/train.py, "
                "scripts/calibrate.py, then scripts/explain.py before starting the dashboard.")
        st.stop()

    st.caption(f"Saved model: {scorer.model_family} · {scorer.model_id} · calibration: {scorer.calibration}")
    metrics = ranking["selected_dev_metrics"]
    baseline = dev["metrics"]["logistic"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Development PR-AUC", f"{metrics['average_precision_pr_auc']:.3f}",
              help="Average precision on the retrospective development cohort")
    c2.metric("Logistic PR-AUC", f"{baseline['average_precision_pr_auc']:.3f}")
    c3.metric("Development AUROC", f"{metrics['roc_auc']:.3f}")
    c4.metric("Development prevalence", f"{metrics['prevalence']:.1%}")
    st.caption(f"Development records: {metrics['n_rows']:,}; positive subscriptions: {metrics['n_positives']:,}. "
               "This dashboard displays development metrics only; final holdout results are documented separately.")

    st.divider()
    st.subheader("Capacity vs. historical capture")
    st.caption("Explore how a *historically labelled development cohort* concentrates subscribers. "
               "This is not the additional subscriptions caused by calling anyone.")
    options = [round(point["capacity_fraction"] * 100) for point in ranking["capacity_curve"]]
    capacity = st.select_slider("Retrospective contact capacity (%)", options=options, value=10)
    point = next(point for point in ranking["capacity_curve"]
                 if round(point["capacity_fraction"] * 100) == capacity)
    p1, p2, p3 = st.columns(3)
    p1.metric("Records in top-k", f"{point['selected_k']:,}")
    p2.metric("Observed precision@k", f"{point['precision_at_k']:.1%}" if point["precision_at_k"] is not None else "N/A")
    p3.metric("Retrospective lift@k", f"{point['lift_at_k']:.2f}×" if point["lift_at_k"] is not None else "N/A")
    st.plotly_chart(capacity_plot(ranking["capacity_curve"], capacity), width="stretch")
    st.caption("The fixed, pre-holdout decision policy remains **top 10%**. Other capacities are exploratory views only.")

    st.divider()
    left, right = st.columns(2)
    with left:
        st.subheader("Probability reliability")
        st.caption(f"Calibration assessment: {calibration['assessment_rows']:,} rows. "
                   f"Raw Brier {calibration['raw_assessment_brier']:.5f}; "
                   f"trial sigmoid {calibration['candidate_assessment_brier']:.5f}. "
                   f"Selected: {scorer.calibration}.")
        st.plotly_chart(calibration_plot(calibration), width="stretch")
    with right:
        st.subheader("Global model explanation")
        st.caption(f"Mean absolute {explanation['method']} contribution, grouped to original "
                   f"features over {explanation['global_sample_rows']} development samples; not causal effects.")
        st.image(str(REPORT / "global_explanation.png"), width="stretch")

    # Optional descriptive PDP uses only frozen DEVELOPMENT inputs and the
    # identical saved scorer; keep this out of the main buyer decision flow.
    pdp_path = REPORT / "pdp_manifest.json"
    if pdp_path.exists():
        try:
            pdp = read_report("pdp_manifest.json")
            if (pdp["model_id"] != scorer.model_id
                    or pdp["source_csv_sha256"] != explanation["source_sha256"]
                    or pdp["model_artifact_sha256"] != explanation["model_artifact_sha256"]):
                raise ValueError("PDP evidence does not match the displayed saved model")
            with st.expander("Additional model sensitivity: age partial dependence"):
                st.caption("Development sample only. Average predictions when age is changed "
                           "but other fields are held fixed. This can create unrealistic feature "
                           "combinations and is NOT a causal estimate.")
                st.image(str(REPORT / "age_partial_dependence.png"), width="stretch")
        except (OSError, ValueError, KeyError) as exc:
            st.error(f"PDP report validation failed: {exc}")
            st.stop()

    st.divider()
    record, submitted = fictional_form()
    if submitted:
        try:
            valid = Prospect.model_validate(record)
            local = scorer.explain(valid.model_dump())
            st.metric("Estimated historical subscription propensity", f"{local['served_probability']:.1%}")
            st.caption(f"Fictional prospect · same model used by /predict · {local['model_id']}")
            names = list(local["contributions"])
            values = [local["contributions"][name] for name in names]
            fig = go.Figure(go.Bar(x=values, y=names, orientation="h", marker_color="#1976d2"))
            fig.update_layout(height=390, margin=dict(l=0, r=0, t=12, b=0),
                              xaxis_title="Contribution to model log-odds (not probability points)")
            st.plotly_chart(fig, width="stretch")
            st.caption("Feature contributions explain the model score, not what would happen if the customer attribute changed.")
        except (ValueError, KeyError) as exc:
            st.error(f"Could not score the fictional prospect: {exc}")

    with st.expander("Method, limitations and provenance"):
        st.markdown("**Pre-contact inputs only:** age, job, marital, education, default, balance, housing, "
                    "loan, pdays, previous and poutcome. **Never** the current-call `duration` or `campaign`. "
                    "Row-random splitting is not a future-period or customer-disjoint test. This is not a deployed "
                    "outreach system. [UCI dataset source](https://archive.ics.uci.edu/dataset/222/bank+marketing).")
        st.code(f"Model ID: {scorer.model_id}\nData source SHA-256: {explanation['source_sha256']}")


if __name__ == "__main__":
    main()
