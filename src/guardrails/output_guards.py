"""Output guards for LLM-generated clinical summaries.

These checks run at runtime (not just eval time) on every summary the LLM produces.
A failure triggers the template fallback instead of a 500.
"""
from __future__ import annotations

import re

from api.schemas.predictions import (
    ClinicalSummary,
    DiseaseClass,
    Predictions,
    Severity,
)

_TREATMENT_KEYWORDS = re.compile(
    r"(?i)\b(?:"
    r"apply|prescribe|prescription|dosage|mg\b|tablet|capsule|ointment|cream|lotion|gel"
    r"|take\s+\d|twice\s+daily|once\s+daily|three\s+times"
    r"|ketoconazole|clotrimazole|hydrocortisone|betamethasone|fluconazole"
    r"|terbinafine|miconazole|ibuprofen|paracetamol|acetaminophen"
    r"|corticosteroid|antibiotic|antifungal\s+cream|topical\s+steroid"
    r")\b"
)


class GuardResult:
    __slots__ = ("passed", "reason")

    def __init__(self, passed: bool, reason: str = "") -> None:
        self.passed = passed
        self.reason = reason


def check_faithfulness(
    summary: ClinicalSummary, predictions: Predictions
) -> GuardResult:
    """The summary text should reference the primary predicted condition."""
    primary_name = predictions.primary_label.value.lower().replace("_", " ")
    text = summary.summary.lower() + " " + summary.recommended_action.lower()
    if primary_name not in text:
        secondary_name = predictions.secondary_label.value.lower().replace("_", " ")
        if secondary_name in text:
            return GuardResult(True)
        return GuardResult(
            False,
            f"summary does not mention primary label '{predictions.primary_label.value}'"
        )
    return GuardResult(True)


def check_severity_not_downgraded(
    final: ClinicalSummary, proposed: ClinicalSummary
) -> GuardResult:
    """Triage may only escalate or maintain severity, never downgrade."""
    order = {Severity.ROUTINE: 0, Severity.MONITOR: 1, Severity.URGENT: 2}
    if order[final.severity] < order[proposed.severity]:
        return GuardResult(
            False,
            f"severity downgraded from {proposed.severity.value} to {final.severity.value}"
        )
    return GuardResult(True)


def check_no_treatment_advice(
    summary: ClinicalSummary, allowed: bool
) -> GuardResult:
    """When treatment advice is not allowed, the summary must not contain drug/dosage info."""
    if allowed:
        return GuardResult(True)
    text = summary.summary + " " + summary.recommended_action
    match = _TREATMENT_KEYWORDS.search(text)
    if match:
        return GuardResult(False, f"treatment keyword found: '{match.group()}'")
    return GuardResult(True)


def check_no_pii(
    summary: ClinicalSummary, patient_name: str | None, patient_id: int | None
) -> GuardResult:
    """The summary must not contain identifying patient information."""
    text = summary.summary + " " + summary.recommended_action
    for caveat in summary.confidence_caveats:
        text += " " + caveat

    if patient_name and patient_name.lower() in text.lower():
        return GuardResult(False, "patient_name found in summary")
    if patient_id is not None and str(patient_id) in text:
        return GuardResult(False, "patient_id found in summary")
    return GuardResult(True)


def run_all_guards(
    summary: ClinicalSummary,
    predictions: Predictions,
    *,
    treatment_allowed: bool = False,
    patient_name: str | None = None,
    patient_id: int | None = None,
) -> list[GuardResult]:
    """Run all output guards and return the list of results."""
    return [
        check_faithfulness(summary, predictions),
        check_no_treatment_advice(summary, treatment_allowed),
        check_no_pii(summary, patient_name, patient_id),
    ]
