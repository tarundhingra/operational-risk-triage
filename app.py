import os
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from evaluation import run_full_evaluation
from risk_engine import DEFAULT_OVERRIDE_CONFIG, analyze_incident

load_dotenv()

st.set_page_config(
    page_title="AI Operational Risk Triage Prototype",
    page_icon="🛡️",
    layout="wide",
)

SEVERITY_BADGES = {
    "Low": "🟢 **LOW**",
    "Medium": "🟡 **MEDIUM**",
    "High": "🟠 **HIGH**",
    "Critical": "🔴 **CRITICAL**",
}

SAMPLE_PROMPTS = {
    "Select a sample incident (optional)...": "",
    "Critical Data Breach (PII Exposed)": (
        "Confirmed external attacker exploited an unpatched API endpoint and exfiltrated "
        "unencrypted PII (names, SSNs, and bank account numbers) for 82,000 customers. "
        "Estimated breach response and regulatory cost is $450,000; investigation is ongoing."
    ),
    "High Severity Checkout Outage": (
        "Primary checkout API suffered severe latency and 35% transaction failures for 3 hours "
        "during peak traffic, affecting 14,500 customers and causing an estimated $65,000 in abandoned cart losses."
    ),
    "Ambiguous Report (Triggers Human Review)": (
        "Several users on social media are complaining that the website feels slow this morning. "
        "Engineering has not verified any outage, customer count, or financial impact yet."
    ),
}

# ---------------------------------------------------------------------------
# Sidebar Configuration
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Configuration")
    api_key_input = st.text_input(
        "Google Gemini API Key",
        value=os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "",
        type="password",
        help="Loaded from .env by default or entered manually here.",
    )
    triage_model = st.text_input(
    "Triage Model",
    value=os.getenv("GEMINI_TRIAGE_MODEL", "gemini-3.8-flash"),
)
    judge_model = st.text_input(
    "DeepEval Judge Model",
    value=os.getenv("GEMINI_JUDGE_MODEL", "gemini-3.8-flash"),
)

    st.divider()
    st.subheader("Critical-Event Overrides")
    ov_breach = st.checkbox(
        "Confirmed Major Security Breach",
        value=DEFAULT_OVERRIDE_CONFIG["confirmed_major_security_breach"],
    )
    ov_data = st.checkbox(
        "Sensitive Data Exposure (PII/PCI)",
        value=DEFAULT_OVERRIDE_CONFIG["sensitive_data_exposure"],
    )
    ov_outage = st.checkbox(
        "Major Ongoing Business Outage",
        value=DEFAULT_OVERRIDE_CONFIG["major_ongoing_business_outage"],
    )

    override_config = {
        "confirmed_major_security_breach": ov_breach,
        "sensitive_data_exposure": ov_data,
        "major_ongoing_business_outage": ov_outage,
    }

    st.divider()
    st.warning(
        "**Prototype Notice:** This tool assists initial operational risk triage only. "
        "It is not production-ready and does not replace human risk judgment or formal sign-off."
    )

st.title("🛡️ AI-Based Operational Risk Incident Detection & Triage")
st.caption("Structured Gemini extraction + deterministic risk-scoring engine + DeepEval & Scikit-learn evaluation")

tab1, tab2 = st.tabs(["📋 Tab 1: Incident Analysis", "📊 Tab 2: Evaluation Dashboard"])

# ===========================================================================
# TAB 1: INCIDENT ANALYSIS
# ===========================================================================
with tab1:
    selected_sample = st.selectbox("Load example incident:", list(SAMPLE_PROMPTS.keys()))
    default_text = SAMPLE_PROMPTS[selected_sample]

    incident_text = st.text_area(
        "Incident Description",
        value=default_text,
        height=140,
        placeholder="Describe what happened, affected systems/customers, known financial loss, and duration...",
    )

    analyse_clicked = st.button("Analyse Incident", type="primary")

    if analyse_clicked:
        if not api_key_input.strip():
            st.error("Please provide a valid Google Gemini API key in the sidebar or `.env` file.")
        elif not incident_text.strip():
            st.warning("Please enter an incident description before analysing.")
        else:
            with st.spinner("Extracting structured facts, computing risk score, and generating assessment..."):
                try:
                    result = analyze_incident(
                        incident_text=incident_text,
                        override_config=override_config,
                        model_name=triage_model,
                        api_key=api_key_input.strip(),
                    )
                    st.session_state["last_triage_result"] = result
                except Exception as exc:
                    st.error(f"Analysis failed: {exc}")

    if "last_triage_result" in st.session_state:
        res = st.session_state["last_triage_result"]
        ext = res.extraction
        sc = res.scoring
        asm = res.assessment

        st.divider()

        # Human-Review Flag Banner
        if sc.needs_human_review:
            st.error(
                "🚩 **HUMAN REVIEW REQUIRED:** Missing or ambiguous details detected. "
                "Do not rely on automated scoring alone."
            )
            for reason in sc.human_review_reasons:
                st.markdown(f"- {reason}")
        else:
            st.success("✅ **Completeness Check Passed:** Key impact attributes were explicitly present.")

        # Top Summary Metrics
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Final Severity", sc.final_severity)
        col2.metric("Total Risk Score", f"{sc.total_risk_score} / 12", delta=f"Base: {sc.base_severity}")
        col3.metric("Incident Category", ext.incident_category)
        col4.metric("Inference Latency", f"{res.latency_seconds} s")

        if sc.override_triggered:
            st.warning(
                f"⚡ **Critical Override Applied:** {', '.join(sc.override_reasons)} "
                f"(Base threshold severity was **{sc.base_severity}**)."
            )

        # Individual Impact Scores
        st.subheader("Individual Impact Dimension Scores (0–3 Scale)")
        s1, s2, s3, s4 = st.columns(4)
        s1.metric(
            "Financial Impact",
            f"{sc.financial_score} / 3",
            delta="Unknown (defaulted 0)" if ext.financial_impact_score is None else "Extracted",
        )
        s2.metric(
            "Customer Impact",
            f"{sc.customer_score} / 3",
            delta="Unknown (defaulted 0)" if ext.customer_impact_score is None else "Extracted",
        )
        s3.metric(
            "Operational Impact",
            f"{sc.operational_score} / 3",
            delta="Unknown (defaulted 0)" if ext.operational_impact_score is None else "Extracted",
        )
        s4.metric(
            "Security & Compliance",
            f"{sc.security_compliance_score} / 3",
            delta="Unknown (defaulted 0)" if ext.security_compliance_score is None else "Extracted",
        )

        # Extracted Information & Risk Explanation
        left_col, right_col = st.columns([1, 1.3])

        with left_col:
            st.subheader("Extracted Structured Information")
            extracted_table = pd.DataFrame(
                [
                    {"Field": "Incident Category", "Value": ext.incident_category},
                    {
                        "Field": "Affected Customers",
                        "Value": str(ext.affected_customers) if ext.affected_customers is not None else "null (Unknown)",
                    },
                    {
                        "Field": "Estimated Financial Loss",
                        "Value": (
                            f"${ext.estimated_financial_loss:,.2f}"
                            if ext.estimated_financial_loss is not None
                            else "null (Unknown)"
                        ),
                    },
                    {
                        "Field": "Incident Duration",
                        "Value": ext.incident_duration if ext.incident_duration is not None else "null (Unknown)",
                    },
                    {"Field": "Confirmed Major Breach", "Value": str(ext.confirmed_major_security_breach)},
                    {"Field": "Sensitive Data Exposure", "Value": str(ext.sensitive_data_exposure)},
                    {"Field": "Major Ongoing Outage", "Value": str(ext.major_ongoing_business_outage)},
                ]
            )
            st.dataframe(extracted_table, use_container_width=True, hide_index=True)

            with st.expander("View Raw Pydantic JSON"):
                st.json(ext.model_dump())

        with right_col:
            st.subheader(f"Risk Explanation ({SEVERITY_BADGES[sc.final_severity]})")
            st.write(asm.classification_explanation)

            st.markdown("**Identified Risk Factors**")
            for rf in asm.identified_risk_factors:
                st.markdown(f"- {rf}")

            st.markdown("**Potential Control Gaps**")
            for cg in asm.potential_control_gaps:
                st.markdown(f"- {cg}")

        st.subheader("Recommended Actions & Escalation")
        act_col, esc_col = st.columns([1.3, 1])
        with act_col:
            st.markdown("**Recommended Mitigation Actions**")
            for idx, action in enumerate(asm.recommended_mitigation_actions, start=1):
                st.markdown(f"{idx}. {action}")
        with esc_col:
            st.markdown("**Escalation Recommendations**")
            st.info(asm.escalation_recommendations)


# ===========================================================================
# TAB 2: EVALUATION DASHBOARD
# ===========================================================================
with tab2:
    st.subheader("Synthetic Dataset Evaluation (20 Operational Risk Incidents)")
    st.write(
        "Evaluates the triage system against `sample_incidents.csv` using **DeepEval (Gemini Judge)** "
        "for semantic quality and **Scikit-learn** for deterministic classification metrics."
    )

    ctrl1, ctrl2 = st.columns([1, 2])
    with ctrl1:
        sample_limit = st.number_input(
            "Number of incidents to evaluate (1–20)",
            min_value=1,
            max_value=20,
            value=20,
            step=1,
            help="Use a smaller number for a quick smoke test, or 20 for the full synthetic benchmark.",
        )
    with ctrl2:
        st.write("")
        st.write("")
        run_eval_clicked = st.button("▶️ Run Evaluation", type="primary")

    if run_eval_clicked:
        if not api_key_input.strip():
            st.error("Please provide a valid Google Gemini API key in the sidebar or `.env` file.")
        else:
            with st.spinner(
                f"Running triage + DeepEval Gemini judge across {sample_limit} synthetic incidents..."
            ):
                try:
                    eval_summary = run_full_evaluation(
                        csv_path="sample_incidents.csv",
                        override_config=override_config,
                        triage_model=triage_model,
                        judge_model=judge_model,
                        api_key=api_key_input.strip(),
                        max_samples=int(sample_limit),
                    )
                    st.session_state["eval_summary"] = eval_summary
                except Exception as exc:
                    st.error(f"Evaluation failed: {exc}")

    if "eval_summary" in st.session_state:
        ev = st.session_state["eval_summary"]
        cls_m = ev["classification_metrics"]
        de_m = ev["deepeval_summary"]
        results_df = ev["results_df"]
        failed_df = ev["failed_df"]

        st.divider()

        # Top KPI Row
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Total Incidents Evaluated", ev["total_incidents"])
        k2.metric("Classification Accuracy", f"{cls_m['accuracy'] * 100:.1f}%")
        k3.metric("Macro F1-Score", f"{cls_m['macro_f1']:.3f}")
        k4.metric("Critical Incident Recall", f"{cls_m['critical_incident_recall'] * 100:.1f}%")
        k5.metric("Avg Gemini Latency", f"{ev['avg_latency_seconds']} s")

        # Section A: DeepEval LLM-as-a-Judge Metrics (Separate from Scikit-learn)
        st.subheader("1. DeepEval LLM-as-a-Judge Metrics (Gemini Judge)")
        de_cols = st.columns(len(de_m))
        for col, (metric_name, avg_score) in zip(de_cols, de_m.items()):
            col.metric(metric_name, f"{avg_score:.3f} / 1.00")

        # Section B: Traditional Scikit-learn Classification Metrics & Confusion Matrix
        st.subheader("2. Traditional Classification Metrics (Scikit-learn)")
        m_col, cm_col = st.columns([1, 1.4])
        with m_col:
            sk_table = pd.DataFrame(
                [
                    {"Metric": "Accuracy", "Score": cls_m["accuracy"]},
                    {"Metric": "Macro Precision", "Score": cls_m["macro_precision"]},
                    {"Metric": "Macro Recall", "Score": cls_m["macro_recall"]},
                    {"Metric": "Macro F1-Score", "Score": cls_m["macro_f1"]},
                    {"Metric": "Critical Incident Recall", "Score": cls_m["critical_incident_recall"]},
                ]
            )
            st.dataframe(sk_table, use_container_width=True, hide_index=True)

        with cm_col:
            st.markdown("**Confusion Matrix (Expected vs. Predicted Severity)**")
            st.dataframe(cls_m["confusion_matrix_df"], use_container_width=True)

        # Section C: Severity Distribution
        st.subheader("3. Severity Distribution (Expected vs. Predicted)")
        dist_df = pd.DataFrame(
            {
                "Expected": results_df["expected_severity"].value_counts(),
                "Predicted": results_df["predicted_severity"].value_counts(),
            }
        ).fillna(0).astype(int)
        st.bar_chart(dist_df)

        # Section D: Failed Evaluation Examples
        st.subheader(f"4. Failed Evaluation Examples ({len(failed_df)} failed)")
        if failed_df.empty:
            st.success("All evaluated test cases passed both severity classification and DeepEval thresholds.")
        else:
            display_cols = [
                "incident_id",
                "expected_severity",
                "predicted_severity",
                "total_risk_score",
                "needs_human_review",
                "failure_details",
                "description",
            ]
            st.dataframe(failed_df[display_cols], use_container_width=True, hide_index=True)

        with st.expander("View Full Per-Incident Evaluation Table"):
            st.dataframe(results_df, use_container_width=True, hide_index=True)