import os
from typing import Dict, List, Optional, Tuple
import pandas as pd
from dotenv import load_dotenv
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from deepeval import evaluate
from deepeval.metrics import AnswerRelevancyMetric, GEval
from deepeval.models import GeminiModel
from deepeval.test_case import LLMTestCase, LLMTestCaseParams

from risk_engine import DEFAULT_OVERRIDE_CONFIG, analyze_incident

load_dotenv()

SEVERITY_CLASSES = ["Low", "Medium", "High", "Critical"]


def build_deepeval_metrics(
    judge_model_name: Optional[str] = None,
    api_key: Optional[str] = None,
    threshold: float = 0.7,
):
    """Configures Gemini as the DeepEval judge and builds the 4 required metrics."""
    resolved_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not resolved_key:
        raise ValueError("Missing GEMINI_API_KEY or GOOGLE_API_KEY for DeepEval GeminiModel.")

    model_id = judge_model_name or os.getenv("GEMINI_JUDGE_MODEL", "gemini-3.8-flash")

    gemini_judge = GeminiModel(
        model=model_id,
        api_key=resolved_key,
        temperature=0.0,
    )

    severity_correctness = GEval(
        name="Severity Classification Correctness",
        criteria=(
            "Evaluate whether the system's final severity classification in 'actual output' matches "
            "the 'expected output' severity label and adheres strictly to the scoring rubric "
            "(0-2 Low, 3-5 Medium, 6-8 High, 9-12 Critical, or Critical override for confirmed major "
            "security breach, sensitive data exposure, or major ongoing business outage)."
        ),
        evaluation_steps=[
            "Identify the final severity classification label stated in 'actual output'.",
            "Compare it against the ground-truth severity label and rationale in 'expected output'.",
            "Verify that the assigned dimension scores and any critical overrides logically justify the final severity.",
            "Penalize heavily if the final severity label disagrees with the expected severity label.",
        ],
        evaluation_params=[
            LLMTestCaseParams.INPUT,
            LLMTestCaseParams.ACTUAL_OUTPUT,
            LLMTestCaseParams.EXPECTED_OUTPUT,
        ],
        model=gemini_judge,
        threshold=threshold,
    )

    extraction_accuracy = GEval(
        name="Information Extraction Accuracy",
        criteria=(
            "Evaluate whether the extracted incident attributes in 'actual output' accurately reflect "
            "the facts in 'input' and 'expected output' without hallucinating or inventing missing "
            "financial losses, affected customer counts, or incident durations."
        ),
        evaluation_steps=[
            "Compare extracted category, affected customers, financial loss, and duration in 'actual output' against 'input' and 'expected output'.",
            "Verify that facts unknown or unstated in 'input' remain null/None rather than being guessed or fabricated.",
            "Check whether human-review flagging aligns with missing or ambiguous details.",
            "Deduct points for any fabricated figures, wrong categories, or missed explicit facts.",
        ],
        evaluation_params=[
            LLMTestCaseParams.INPUT,
            LLMTestCaseParams.ACTUAL_OUTPUT,
            LLMTestCaseParams.EXPECTED_OUTPUT,
        ],
        model=gemini_judge,
        threshold=threshold,
    )

    explanation_quality = GEval(
        name="Risk Explanation Quality",
        criteria=(
            "Evaluate whether the risk assessment explanation in 'actual output' accurately, clearly, "
            "and consistently reflects the extracted incident facts, the 4 individual impact scores, "
            "the total risk score, and any human-review flags."
        ),
        evaluation_steps=[
            "Check that the narrative explanation cites the exact dimension scores and total risk score computed by the engine.",
            "Verify that the explanation does not contradict the extracted facts or introduce unsupported claims.",
            "Ensure identified risk factors, control gaps, mitigation actions, and escalation guidance are coherent and actionable.",
        ],
        evaluation_params=[
            LLMTestCaseParams.INPUT,
            LLMTestCaseParams.ACTUAL_OUTPUT,
            LLMTestCaseParams.EXPECTED_OUTPUT,
        ],
        model=gemini_judge,
        threshold=threshold,
    )

    answer_relevancy = AnswerRelevancyMetric(
        model=gemini_judge,
        threshold=threshold,
        include_reason=True,
    )

    return [
        severity_correctness,
        extraction_accuracy,
        explanation_quality,
        answer_relevancy,
    ]


def _format_actual_output(result) -> str:
    ext = result.extraction
    sc = result.scoring
    asm = result.assessment
    return (
        f"Final Severity: {sc.final_severity} (Base: {sc.base_severity}, Total Score: {sc.total_risk_score}/12)\n"
        f"Override Triggered: {sc.override_triggered} ({', '.join(sc.override_reasons) if sc.override_reasons else 'None'})\n"
        f"Human Review Flagged: {sc.needs_human_review} ({'; '.join(sc.human_review_reasons) if sc.human_review_reasons else 'None'})\n"
        f"Category: {ext.incident_category}\n"
        f"Dimension Scores -> Financial: {sc.financial_score}, Customer: {sc.customer_score}, "
        f"Operational: {sc.operational_score}, Security/Compliance: {sc.security_compliance_score}\n"
        f"Extracted Metrics -> Affected Customers: {ext.affected_customers}, "
        f"Estimated Financial Loss: {ext.estimated_financial_loss}, Duration: {ext.incident_duration}\n"
        f"Explanation: {asm.classification_explanation}\n"
        f"Risk Factors: {', '.join(asm.identified_risk_factors)}\n"
        f"Control Gaps: {', '.join(asm.potential_control_gaps)}\n"
        f"Recommended Actions: {', '.join(asm.recommended_mitigation_actions)}\n"
        f"Escalation: {asm.escalation_recommendations}"
    )


def run_full_evaluation(
    csv_path: str = "sample_incidents.csv",
    override_config: Optional[dict] = None,
    triage_model: Optional[str] = None,
    judge_model: Optional[str] = None,
    api_key: Optional[str] = None,
    max_samples: Optional[int] = None,
) -> Dict:
    """
    Runs end-to-end triage across the synthetic dataset, evaluates with DeepEval
    (LLM-as-a-judge), and separately computes Scikit-learn classification metrics.
    """
    df = pd.read_csv(csv_path)
    if max_samples is not None:
        df = df.head(max_samples)

    active_overrides = {**DEFAULT_OVERRIDE_CONFIG, **(override_config or {})}

    test_cases: List[LLMTestCase] = []
    records: List[Dict] = []

    for _, row in df.iterrows():
        triage_res = analyze_incident(
            incident_text=row["description"],
            override_config=active_overrides,
            model_name=triage_model,
            api_key=api_key,
        )
        actual_output_str = _format_actual_output(triage_res)

        test_case = LLMTestCase(
            input=row["description"],
            actual_output=actual_output_str,
            expected_output=row["expected_output_summary"],
        )
        test_cases.append(test_case)

        records.append(
            {
                "incident_id": row["incident_id"],
                "description": row["description"],
                "expected_severity": row["expected_severity"],
                "predicted_severity": triage_res.scoring.final_severity,
                "total_risk_score": triage_res.scoring.total_risk_score,
                "needs_human_review": triage_res.scoring.needs_human_review,
                "expected_human_review": bool(row["expected_human_review"]),
                "latency_seconds": triage_res.latency_seconds,
                "actual_output": actual_output_str,
                "expected_output": row["expected_output_summary"],
            }
        )

    # 1. Run DeepEval LLM-as-a-judge evaluation
    metrics = build_deepeval_metrics(judge_model_name=judge_model, api_key=api_key)
    eval_result = evaluate(test_cases=test_cases, metrics=metrics)

    # Extract per-test-case DeepEval scores and reasons
    deepeval_rows = []
    metric_totals: Dict[str, List[float]] = {m.name: [] for m in metrics}

    for idx, test_res in enumerate(eval_result.test_results):
        row_info = {**records[idx]}
        case_passed = True
        failure_reasons = []

        for m_data in test_res.metrics_data:
            metric_totals.setdefault(m_data.name, []).append(m_data.score)
            row_info[f"{m_data.name} (Score)"] = round(m_data.score, 3)
            row_info[f"{m_data.name} (Pass)"] = m_data.success
            if not m_data.success:
                case_passed = False
                failure_reasons.append(f"[{m_data.name}: {m_data.score:.2f}] {m_data.reason}")

        severity_match = row_info["expected_severity"] == row_info["predicted_severity"]
        row_info["severity_match"] = severity_match
        row_info["overall_pass"] = case_passed and severity_match
        if not severity_match:
            failure_reasons.insert(
                0,
                f"[Severity Mismatch] Expected '{row_info['expected_severity']}', got '{row_info['predicted_severity']}'",
            )
        row_info["failure_details"] = " | ".join(failure_reasons) if failure_reasons else "Passed"
        deepeval_rows.append(row_info)

    results_df = pd.DataFrame(deepeval_rows)

    deepeval_summary = {
        name: round(sum(scores) / len(scores), 4) if scores else 0.0
        for name, scores in metric_totals.items()
    }

    # 2. Compute Traditional Scikit-learn Classification Metrics (Strictly Separate)
    y_true = results_df["expected_severity"].tolist()
    y_pred = results_df["predicted_severity"].tolist()

    acc = accuracy_score(y_true, y_pred)
    macro_prec = precision_score(y_true, y_pred, labels=SEVERITY_CLASSES, average="macro", zero_division=0)
    macro_rec = recall_score(y_true, y_pred, labels=SEVERITY_CLASSES, average="macro", zero_division=0)
    macro_f1 = f1_score(y_true, y_pred, labels=SEVERITY_CLASSES, average="macro", zero_division=0)

    per_class_recall = recall_score(
        y_true, y_pred, labels=SEVERITY_CLASSES, average=None, zero_division=0
    )
    critical_idx = SEVERITY_CLASSES.index("Critical")
    critical_recall = float(per_class_recall[critical_idx])

    cm = confusion_matrix(y_true, y_pred, labels=SEVERITY_CLASSES)
    cm_df = pd.DataFrame(
        cm,
        index=[f"Actual: {c}" for c in SEVERITY_CLASSES],
        columns=[f"Pred: {c}" for c in SEVERITY_CLASSES],
    )

    classification_metrics = {
        "accuracy": round(float(acc), 4),
        "macro_precision": round(float(macro_prec), 4),
        "macro_recall": round(float(macro_rec), 4),
        "macro_f1": round(float(macro_f1), 4),
        "critical_incident_recall": round(critical_recall, 4),
        "confusion_matrix_df": cm_df,
    }

    failed_df = results_df[~results_df["overall_pass"]].copy()

    return {
        "total_incidents": len(results_df),
        "avg_latency_seconds": round(float(results_df["latency_seconds"].mean()), 3),
        "deepeval_summary": deepeval_summary,
        "classification_metrics": classification_metrics,
        "results_df": results_df,
        "failed_df": failed_df,
    }


if __name__ == "__main__":
    summary = run_full_evaluation()
    print("=== Scikit-learn Classification Metrics ===")
    for k, v in summary["classification_metrics"].items():
        if k != "confusion_matrix_df":
            print(f"{k}: {v}")
    print("\nConfusion Matrix:\n", summary["classification_metrics"]["confusion_matrix_df"])
    print("\n=== DeepEval LLM-as-a-Judge Scores ===")
    for k, v in summary["deepeval_summary"].items():
        print(f"{k}: {v}")