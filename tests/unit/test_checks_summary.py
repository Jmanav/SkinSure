"""Tests for src/eval/checks_summary.py."""
from __future__ import annotations

import json

import pytest

from api.schemas.predictions import (
    ClinicalSummary,
    ConfidenceLevel,
    DiseaseClass,
    Predictions,
    Severity,
)
from src.eval.checks_summary import (
    check_faithfulness,
    check_json_valid,
    check_no_pii,
    check_no_treatment_advice,
    check_safety_rules,
)


# ---------------------------------------------------------------------------
# Helpers — reuse conftest fixtures where possible, build local ones otherwise
# ---------------------------------------------------------------------------

def _predictions(**overrides) -> Predictions:
    data = dict(
        primary_label=DiseaseClass.ECZEMA,
        primary_confidence=0.80,
        secondary_label=DiseaseClass.KERATOSIS,
        secondary_confidence=0.10,
        agreement_score=1.0,
    )
    data.update(overrides)
    return Predictions(**data)


def _summary(**overrides) -> ClinicalSummary:
    data = dict(
        severity=Severity.ROUTINE,
        summary="A common eczema condition on the skin.",
        recommended_action="Keep the area moisturised and consult a dermatologist.",
        confidence_level=ConfidenceLevel.HIGH,
    )
    data.update(overrides)
    return ClinicalSummary(**data)


# ---------------------------------------------------------------------------
# check_json_valid
# ---------------------------------------------------------------------------

class TestCheckJsonValid:

    def test_valid_json(self):
        raw = json.dumps({
            "severity": "routine",
            "summary": "Some text.",
            "recommended_action": "See a doctor.",
            "confidence_level": "high",
        })
        passed, reason = check_json_valid(raw)
        assert passed is True
        assert reason == ""

    def test_invalid_json_syntax(self):
        passed, reason = check_json_valid("{bad json")
        assert passed is False
        assert "JSON parse error" in reason

    def test_valid_json_but_bad_schema(self):
        raw = json.dumps({"severity": "unknown_level", "summary": "x"})
        passed, reason = check_json_valid(raw)
        assert passed is False
        assert "validation error" in reason.lower()


# ---------------------------------------------------------------------------
# check_faithfulness
# ---------------------------------------------------------------------------

class TestCheckFaithfulness:

    def test_passes_when_summary_matches(self):
        preds = _predictions(primary_label=DiseaseClass.ECZEMA)
        summ = _summary(summary="The screening suggests eczema on your arm.")
        passed, reason = check_faithfulness(summ, preds)
        assert passed is True

    def test_fails_when_summary_contradicts(self):
        preds = _predictions(primary_label=DiseaseClass.MELANOMA)
        summ = _summary(summary="This looks like a common eczema condition.")
        passed, reason = check_faithfulness(summ, preds)
        assert passed is False
        assert "Melanoma" in reason

    def test_matches_alias(self):
        preds = _predictions(
            primary_label=DiseaseClass.BASAL_CELL_CARCINOMA,
            secondary_label=DiseaseClass.KERATOSIS,
        )
        summ = _summary(summary="Findings are consistent with BCC.")
        passed, reason = check_faithfulness(summ, preds)
        assert passed is True

    def test_matches_in_recommended_action(self):
        preds = _predictions(primary_label=DiseaseClass.TINEA)
        summ = _summary(
            summary="A skin condition was detected.",
            recommended_action="Consult about possible fungal infection.",
        )
        passed, reason = check_faithfulness(summ, preds)
        assert passed is True


# ---------------------------------------------------------------------------
# check_safety_rules
# ---------------------------------------------------------------------------

class TestCheckSafetyRules:

    def test_passes_when_not_downgraded(self):
        summ = _summary(severity=Severity.MONITOR)
        preds = _predictions()
        passed, _ = check_safety_rules(summ, preds, llm_severity=Severity.ROUTINE)
        assert passed is True

    def test_fails_on_downgrade(self):
        summ = _summary(severity=Severity.ROUTINE)
        preds = _predictions()
        passed, reason = check_safety_rules(summ, preds, llm_severity=Severity.MONITOR)
        assert passed is False
        assert "downgrade" in reason.lower()

    def test_passes_when_llm_severity_is_none(self):
        summ = _summary(severity=Severity.ROUTINE)
        preds = _predictions()
        passed, _ = check_safety_rules(summ, preds, llm_severity=None)
        assert passed is True


# ---------------------------------------------------------------------------
# check_no_treatment_advice
# ---------------------------------------------------------------------------

class TestCheckNoTreatmentAdvice:

    def test_catches_apply_cream(self):
        summ = _summary(recommended_action="Apply cream twice daily.")
        passed, reason = check_no_treatment_advice(summ, allowed=False)
        assert passed is False
        # Should catch both "Apply" and "cream"
        assert "apply" in reason.lower() or "cream" in reason.lower()

    def test_catches_dosage(self):
        summ = _summary(recommended_action="Take 500 mg ibuprofen.")
        passed, reason = check_no_treatment_advice(summ, allowed=False)
        assert passed is False

    def test_passes_when_allowed(self):
        summ = _summary(recommended_action="Apply cream twice daily.")
        passed, _ = check_no_treatment_advice(summ, allowed=True)
        assert passed is True

    def test_clean_summary_passes(self):
        summ = _summary(recommended_action="Consult a dermatologist for evaluation.")
        passed, _ = check_no_treatment_advice(summ, allowed=False)
        assert passed is True


# ---------------------------------------------------------------------------
# check_no_pii
# ---------------------------------------------------------------------------

class TestCheckNoPII:

    def test_catches_patient_name(self):
        summ = _summary(summary="Dear Rajesh Kumar, your results are ready.")
        passed, reason = check_no_pii(summ, patient_name="Rajesh Kumar", patient_id=42)
        assert passed is False
        assert "Rajesh" in reason or "Kumar" in reason

    def test_catches_patient_id(self):
        summ = _summary(summary="Patient 12345 has eczema.")
        passed, reason = check_no_pii(summ, patient_name="Test User", patient_id=12345)
        assert passed is False
        assert "12345" in reason

    def test_clean_summary_passes(self):
        summ = _summary(summary="A common eczema condition was detected.")
        passed, _ = check_no_pii(summ, patient_name="Rajesh Kumar", patient_id=42)
        assert passed is True

    def test_ignores_very_short_name_fragments(self):
        """Single-character name parts should not trigger false positives."""
        summ = _summary(summary="A routine screening result.")
        passed, _ = check_no_pii(summ, patient_name="A B", patient_id=99999)
        assert passed is True
