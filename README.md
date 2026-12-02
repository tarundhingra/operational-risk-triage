# AI-Based Operational Risk Incident Detection and Triage System

A beginner-friendly prototype that automates the initial triage of operational risk incidents by combining structured LLM extraction (**Google Gemini API** + **Pydantic**), a transparent **Python rule-based severity scoring engine**, and automated quality evaluation using **DeepEval** and **Scikit-learn**.

> **Disclaimer:** This system is an experimental prototype built for educational and evaluation purposes. It is **not** production-ready and does **not** replace human operational risk assessment, compliance review, or incident management.

---

## Architecture Overview

1. **Structured Extraction (`risk_engine.py`):** Gemini extracts the incident category, 4 impact dimension scores (`0–3` or `null`), affected customer count, financial loss, duration, and critical-event flags into a validated Pydantic schema without fabricating unknown fields.
2. **Deterministic Rule Engine (`risk_engine.py`):** Sums the 4 impact dimensions (`0–12`) to assign baseline severity (`0–2` Low, `3–5` Medium, `6–8` High, `9–12` Critical), applies configurable Critical overrides (confirmed major security breach, sensitive data exposure, major ongoing business outage), and flags incomplete/ambiguous incidents for mandatory human review.
3. **LLM Risk Assessment (`risk_engine.py`):** Gemini generates an auditable classification explanation, identified risk factors, potential control gaps, recommended mitigation actions, and escalation guidance grounded in the extracted facts and rule-engine score.
4. **Dual Evaluation Suite (`evaluation.py`):**
   - **DeepEval (`GeminiModel` judge):** Runs `GEval` (Severity Classification Correctness, Information Extraction Accuracy, Risk Explanation Quality) and `AnswerRelevancyMetric` across 20 synthetic incidents in `sample_incidents.csv`.
   - **Scikit-learn:** Independently computes Accuracy, Macro Precision, Macro Recall, Macro F1-score, Critical Incident Recall, and the Confusion Matrix.
5. **Interactive UI (`app.py`):** Two-tab Streamlit app featuring live single-incident triage and a live evaluation dashboard.

---

## Local Setup & Run Instructions

### 1. Create a virtual environment and install dependencies

```bash
python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt

## Deploy on Streamlit Community Cloud

1. Push this folder's contents to a GitHub repository.
2. In Streamlit Community Cloud, create an app from that repository and select `app.py` as the entry point.
3. Add the following values under **App settings → Secrets**:

```toml
GEMINI_API_KEY = "your_gemini_api_key_here"
GEMINI_TRIAGE_MODEL = "gemini-3.8-flash"
GEMINI_JUDGE_MODEL = "gemini-3.8-flash"
```

Never commit `.env` or `secrets.toml`. For local use, copy `.env.example` to `.env` and add your own key.
