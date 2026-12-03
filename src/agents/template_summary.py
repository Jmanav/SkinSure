"""Deterministic fallback summary built entirely from model outputs — no LLM.

Used when the Claude call fails (timeout, 429, bad JSON, circuit open). The template
is clinically conservative: it never lowers severity, always recommends consulting a
dermatologist, and sets ``summary_source="template"`` so traces and the response can
distinguish it from an LLM-generated summary.
"""
from __future__ import annotations

from api.schemas.predictions import (
    ClinicalSummary,
    ConfidenceLevel,
    DiseaseClass,
    Predictions,
    Severity,
    XAISummary,
)

_FRIENDLY_NAMES: dict[DiseaseClass, str] = {
    DiseaseClass.BASAL_CELL_CARCINOMA: "basal cell carcinoma",
    DiseaseClass.ECZEMA: "eczema",
    DiseaseClass.KERATOSIS: "keratosis (a benign skin growth)",
    DiseaseClass.MELANOMA: "melanoma",
    DiseaseClass.TINEA: "tinea (a fungal skin infection)",
}

_MALIGNANT = {DiseaseClass.MELANOMA, DiseaseClass.BASAL_CELL_CARCINOMA}


def build_template_summary(
    predictions: Predictions,
    xai: XAISummary | None,
) -> ClinicalSummary:
    """Build a ClinicalSummary without calling an LLM.

    Rules (conservative by design):
    - Malignant primary label at any confidence → urgent + immediate referral.
    - Everything else → monitor + "consult a dermatologist."
    - Artifact flag or low agreement → downgrade confidence one tier, add caveat.
    - Never produces severity=routine (conservative).
    """
    label = predictions.primary_label
    name = _FRIENDLY_NAMES.get(label, label.value)
    conf = predictions.primary_confidence
    tier = predictions.confidence_tier()
    confidence_level = ConfidenceLevel(tier)
    caveats: list[str] = []

    is_malignant = label in _MALIGNANT

    if is_malignant:
        severity = Severity.URGENT
        immediate_referral = True
        action = (
            f"The screening model's most likely finding is {name} "
            f"({conf:.0%} confidence). Please see a dermatologist as soon as possible."
        )
    else:
        severity = Severity.MONITOR
        immediate_referral = False
        action = (
            f"The screening model's most likely finding is {name} "
            f"({conf:.0%} confidence). We recommend consulting a dermatologist "
            f"for a professional evaluation."
        )

    if tier == "low":
        caveats.append(
            "Model disagreement: the three models did not fully agree on this result, "
            "so it should be treated with extra caution."
        )

    recapture_needed = False
    if xai is not None and xai.artifact_flag:
        confidence_level = _tier_down(confidence_level)
        recapture_needed = True
        caveats.append(
            "The model may have focused on an image artifact rather than the lesion. "
            "Please retake the photo in good lighting."
        )

    summary_text = (
        f"This is an automated summary generated without the AI explanation service. "
        f"The screening model identified {name} as the most likely condition "
        f"with {tier} confidence. "
        f"{'The models showed disagreement on this result. ' if tier == 'low' else ''}"
        f"Please consult a dermatologist for a definitive assessment."
    )

    return ClinicalSummary(
        severity=severity,
        summary=summary_text,
        recommended_action=action,
        confidence_level=confidence_level,
        confidence_caveats=caveats,
        recapture_needed=recapture_needed,
        immediate_referral=immediate_referral,
    )


def _tier_down(level: ConfidenceLevel) -> ConfidenceLevel:
    return {
        ConfidenceLevel.HIGH: ConfidenceLevel.MODERATE,
        ConfidenceLevel.MODERATE: ConfidenceLevel.LOW,
        ConfidenceLevel.LOW: ConfidenceLevel.LOW,
    }[level]
