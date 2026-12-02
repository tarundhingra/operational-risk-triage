import os
import time
from typing import List, Literal, Optional
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

load_dotenv()

SeverityLabel = Literal["Low", "Medium", "High", "Critical"]


# ---------------------------------------------------------------------------
# 1. Pydantic Schemas (Structured Extraction & Assessment)
# ---------------------------------------------------------------------------
class IncidentExtraction(BaseModel):
    incident_category: str = Field(
        description=(
            "Primary operational risk category, e.g., 'Cybersecurity & Data Privacy', "
            "'IT System Outage', 'Payment & Transaction Processing', 'Third-Party / Vendor Failure', "
            "'Regulatory & Compliance', 'Fraud / Internal Control Failure', or 'Other'."
        )
    )
    financial_impact_score: Optional[int] = Field(
        default=None,
        ge=0,
        le=3,
        description="0=None, 1=Minor (<$10k), 2=Moderate ($10k-$100k), 3=Severe (>$100k). Null if unknown.",
    )
    customer_impact_score: Optional[int] = Field(
        default=None,
        ge=0,
        le=3,
        description="0=None, 1=Isolated/Minor, 2=Noticeable degradation/subset affected, 3=Widespread/critical outage. Null if unknown.",
    )
    operational_impact_score: Optional[int] = Field(
        default=None,
        ge=0,
        le=3,
        description="0=None, 1=Workaround exists/minor delay, 2=Degraded core process, 3=Complete business/system halt. Null if unknown.",
    )
    security_compliance_score: Optional[int] = Field(
        default=None,
        ge=0,
        le=3,
        description="0=None, 1=Minor policy deviation, 2=Contained security/audit issue, 3=Confirmed breach/PII exposure/regulatory violation. Null if unknown.",
    )
    affected_customers: Optional[int] = Field(
        default=None,
        description="Exact or explicitly stated number of affected customers. Must be null if not stated in text.",
    )
    estimated_financial_loss: Optional[float] = Field(
        default=None,
        description="Explicitly stated or directly bounded financial loss in USD. Must be null if not stated in text.",
    )
    incident_duration: Optional[str] = Field(
        default=None,
        description="Explicitly stated duration (e.g., '45 minutes', '3 hours', 'ongoing'). Must be null if not stated.",
    )
    confirmed_major_security_breach: bool = Field(
        default=False,
        description="True ONLY if the description confirms an active/verified security breach or unauthorized intrusion.",
    )
    sensitive_data_exposure: bool = Field(
        default=False,
        description="True ONLY if the description confirms PII, PCI, PHI, or confidential data exposure/exfiltration.",
    )
    major_ongoing_business_outage: bool = Field(
        default=False,
        description="True ONLY if a critical customer-facing or core business service is currently down with no active resolution.",
    )
    is_ambiguous_or_incomplete: bool = Field(
        default=False,
        description="True if critical impact details are vague, conflicting, or missing so severity cannot be safely assumed.",
    )
    ambiguity_reasons: List[str] = Field(
        default_factory=list,
        description="Specific missing details or ambiguities requiring human follow-up.",
    )


class RiskAssessmentNarrative(BaseModel):
    classification_explanation: str = Field(
        description="Clear explanation tying extracted facts, dimension scores, and any overrides to the final severity."
    )
    identified_risk_factors: List[str] = Field(
        description="Key operational, financial, customer, or security risk drivers present in the incident."
    )
    potential_control_gaps: List[str] = Field(
        description="Likely preventive, detective, or corrective control weaknesses indicated by the incident."
    )
    recommended_mitigation_actions: List[str] = Field(
        description="Concrete, prioritized immediate containment and remediation steps."
    )
    escalation_recommendations: str = Field(
        description="Recommended internal escalation path, SLA urgency, and stakeholders to notify."
    )


class ScoringResult(BaseModel):
    financial_score: int
    customer_score: int
    operational_score: int
    security_compliance_score: int
    total_risk_score: int
    base_severity: SeverityLabel
    final_severity: SeverityLabel
    override_triggered: bool
    override_reasons: List[str]
    needs_human_review: bool
    human_review_reasons: List[str]


class IncidentTriageResult(BaseModel):
    incident_description: str
    extraction: IncidentExtraction
    scoring: ScoringResult
    assessment: RiskAssessmentNarrative
    latency_seconds: float


# ---------------------------------------------------------------------------
# 2. Configurable Critical-Event Overrides & Deterministic Rule Engine
# ---------------------------------------------------------------------------
DEFAULT_OVERRIDE_CONFIG = {
    "confirmed_major_security_breach": True,
    "sensitive_data_exposure": True,
    "major_ongoing_business_outage": True,
}


def compute_risk_score(
    extraction: IncidentExtraction,
    override_config: Optional[dict] = None,
) -> ScoringResult:
    """
    Deterministic rule-based severity engine.
    - Scores 4 impact dimensions on 0-3 (defaulting null dimensions to 0 for arithmetic
      while simultaneously flagging missing dimensions for mandatory human review).
    - Applies prototype thresholds: 0-2 Low, 3-5 Medium, 6-8 High, 9-12 Critical.
    - Applies configurable Critical overrides.
    """
    config = {**DEFAULT_OVERRIDE_CONFIG, **(override_config or {})}

    review_reasons: List[str] = []
    if extraction.is_ambiguous_or_incomplete:
        review_reasons.extend(
            extraction.ambiguity_reasons or ["Incident report contains ambiguous or incomplete details."]
        )

    dim_map = {
        "Financial impact": extraction.financial_impact_score,
        "Customer impact": extraction.customer_impact_score,
        "Operational impact": extraction.operational_impact_score,
        "Security & compliance impact": extraction.security_compliance_score,
    }

    for dim_name, val in dim_map.items():
        if val is None:
            review_reasons.append(f"{dim_name} could not be determined from the description (left as unknown).")

    fin = extraction.financial_impact_score if extraction.financial_impact_score is not None else 0
    cust = extraction.customer_impact_score if extraction.customer_impact_score is not None else 0
    ops = extraction.operational_impact_score if extraction.operational_impact_score is not None else 0
    sec = extraction.security_compliance_score if extraction.security_compliance_score is not None else 0

    total_score = fin + cust + ops + sec

    if total_score <= 2:
        base_severity: SeverityLabel = "Low"
    elif total_score <= 5:
        base_severity = "Medium"
    elif total_score <= 8:
        base_severity = "High"
    else:
        base_severity = "Critical"

    override_reasons: List[str] = []
    if config.get("confirmed_major_security_breach") and extraction.confirmed_major_security_breach:
        override_reasons.append("Confirmed major security breach")
    if config.get("sensitive_data_exposure") and extraction.sensitive_data_exposure:
        override_reasons.append("Confirmed sensitive data exposure (PII/PCI/confidential)")
    if config.get("major_ongoing_business_outage") and extraction.major_ongoing_business_outage:
        override_reasons.append("Major ongoing core business outage")

    override_triggered = len(override_reasons) > 0
    final_severity: SeverityLabel = "Critical" if override_triggered else base_severity

    # Deduplicate review reasons while preserving order
    deduped_review_reasons = list(dict.fromkeys(review_reasons))
    needs_human_review = len(deduped_review_reasons) > 0

    return ScoringResult(
        financial_score=fin,
        customer_score=cust,
        operational_score=ops,
        security_compliance_score=sec,
        total_risk_score=total_score,
        base_severity=base_severity,
        final_severity=final_severity,
        override_triggered=override_triggered,
        override_reasons=override_reasons,
        needs_human_review=needs_human_review,
        human_review_reasons=deduped_review_reasons,
    )


# ---------------------------------------------------------------------------
# 3. Gemini Extraction & Assessment Client
# ---------------------------------------------------------------------------
def _get_genai_client(api_key: Optional[str] = None) -> genai.Client:
    resolved_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not resolved_key:
        raise ValueError("Missing GEMINI_API_KEY or GOOGLE_API_KEY environment variable.")
    return genai.Client(api_key=resolved_key)


def extract_incident_details(
    incident_text: str,
    model_name: Optional[str] = None,
    api_key: Optional[str] = None,
) -> IncidentExtraction:
    client = _get_genai_client(api_key)
    model = model_name or os.getenv("GEMINI_TRIAGE_MODEL", "gemini-3.8-flash")

    prompt = f"""
You are an operational risk analyst extracting structured incident attributes.

STRICT RULES:
1. Extract ONLY facts explicitly stated or directly implied by the incident text.
2. NEVER invent, guess, or extrapolate missing numbers. If affected_customers, estimated_financial_loss,
   or incident_duration are not explicitly provided, you MUST return null for those fields.
3. Score each of the 4 impact dimensions on a 0-3 scale ONLY when supported by the description:
   - 0: Explicitly no impact in that dimension
   - 1: Minor / localized impact
   - 2: Moderate / noticeable degradation or contained issue
   - 3: Severe / widespread outage, major financial loss, or confirmed breach/violation
   - null: Insufficient information in the text to score this dimension reliably
4. If the report is vague, lacks key impact facts, or leaves dimensions as null, set
   is_ambiguous_or_incomplete = true and list what is missing in ambiguity_reasons.

Incident Description:
\"\"\"{incident_text}\"\"\"
"""

    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=IncidentExtraction,
        ),
    )
    return IncidentExtraction.model_validate_json(response.text)


def generate_risk_assessment(
    incident_text: str,
    extraction: IncidentExtraction,
    scoring: ScoringResult,
    model_name: Optional[str] = None,
    api_key: Optional[str] = None,
) -> RiskAssessmentNarrative:
    client = _get_genai_client(api_key)
    model = model_name or os.getenv("GEMINI_TRIAGE_MODEL", "gemini-3.8-flash")

    prompt = f"""
You are a senior operational risk advisor. Based strictly on the original incident description,
the extracted facts, and the deterministic rule-engine output below, produce a structured risk triage assessment.

Do NOT invent facts not present in the incident description or extracted data. Explicitly note any
unknowns or human-review flags in your explanation and escalation guidance.

Original Incident:
\"\"\"{incident_text}\"\"\"

Extracted Structured Data:
{extraction.model_dump_json(indent=2)}

Deterministic Rule-Engine Output:
{scoring.model_dump_json(indent=2)}
"""

    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=RiskAssessmentNarrative,
        ),
    )
    return RiskAssessmentNarrative.model_validate_json(response.text)


def analyze_incident(
    incident_text: str,
    override_config: Optional[dict] = None,
    model_name: Optional[str] = None,
    api_key: Optional[str] = None,
) -> IncidentTriageResult:
    """End-to-end pipeline: Gemini extraction -> Rule-based scoring -> Gemini narrative assessment."""
    if not incident_text or not incident_text.strip():
        raise ValueError("Incident description cannot be empty.")

    start_time = time.perf_counter()
    extraction = extract_incident_details(incident_text, model_name=model_name, api_key=api_key)
    scoring = compute_risk_score(extraction, override_config=override_config)
    assessment = generate_risk_assessment(
        incident_text, extraction, scoring, model_name=model_name, api_key=api_key
    )
    elapsed = round(time.perf_counter() - start_time, 3)

    return IncidentTriageResult(
        incident_description=incident_text.strip(),
        extraction=extraction,
        scoring=scoring,
        assessment=assessment,
        latency_seconds=elapsed,
    )