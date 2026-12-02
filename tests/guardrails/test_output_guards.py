"""Tests for output guards."""
from api.schemas.predictions import (
    ClinicalSummary,
    ConfidenceLevel,
    DiseaseClass,
    Predictions,
    Severity,
)
from src.guardrails.output_guards import (
    check_faithfulness,
    check_no_pii,
    check_no_treatment_advice,
    run_all_guards,
)


def _preds(primary=DiseaseClass.ECZEMA):
    other = DiseaseClass.TINEA if primary != DiseaseClass.TINEA else DiseaseClass.ECZEMA
    return Predictions(
        primary_label=primary,
        primary_confidence=0.72,
        secondary_label=other,
        secondary_confidence=0.15,
        agreement_score=0.67,
    )


def _summary(text="The screening suggests eczema.", action="Consult a dermatologist.",
             severity=Severity.MONITOR, referral=False):
    return ClinicalSummary(
        severity=severity,
        summary=text,
        recommended_action=action,
        confidence_level=ConfidenceLevel.MODERATE,
        immediate_referral=referral,
    )


class TestFaithfulness:
    def test_passes_when_primary_mentioned(self):
        result = check_faithfulness(_summary(), _preds())
        assert result.passed

    def test_fails_when_wrong_condition(self):
        result = check_faithfulness(
            _summary(text="This looks like melanoma."),
            _preds(primary=DiseaseClass.ECZEMA),
        )
        assert not result.passed

    def test_passes_when_secondary_mentioned(self):
        result = check_faithfulness(
            _summary(text="This may be tinea."),
            _preds(primary=DiseaseClass.ECZEMA),
        )
        assert result.passed


class TestNoTreatmentAdvice:
    def test_passes_when_no_drugs(self):
        result = check_no_treatment_advice(_summary(), allowed=False)
        assert result.passed

    def test_fails_when_cream_mentioned(self):
        result = check_no_treatment_advice(
            _summary(action="Apply antifungal cream twice daily."),
            allowed=False,
        )
        assert not result.passed

    def test_passes_when_allowed(self):
        result = check_no_treatment_advice(
            _summary(action="Apply antifungal cream twice daily."),
            allowed=True,
        )
        assert result.passed

    def test_catches_specific_drug(self):
        result = check_no_treatment_advice(
            _summary(action="Use ketoconazole 2% shampoo."),
            allowed=False,
        )
        assert not result.passed

    def test_catches_dosage(self):
        result = check_no_treatment_advice(
            _summary(action="Take 500mg paracetamol."),
            allowed=False,
        )
        assert not result.passed


class TestNoPii:
    def test_passes_clean_summary(self):
        result = check_no_pii(_summary(), "Rahul Kumar", 42)
        assert result.passed

    def test_fails_when_name_leaked(self):
        result = check_no_pii(
            _summary(text="Rahul Kumar's screening suggests eczema."),
            "Rahul Kumar", 42,
        )
        assert not result.passed

    def test_fails_when_id_leaked(self):
        result = check_no_pii(
            _summary(text="Patient 42 shows signs of eczema."),
            "Rahul Kumar", 42,
        )
        assert not result.passed


class TestRunAllGuards:
    def test_all_pass_on_clean_summary(self):
        results = run_all_guards(
            _summary(), _preds(),
            patient_name="Test", patient_id=99,
        )
        assert all(r.passed for r in results)

    def test_mixed_results(self):
        results = run_all_guards(
            _summary(action="Apply ketoconazole cream."),
            _preds(),
            treatment_allowed=False,
            patient_name="Test", patient_id=99,
        )
        failed = [r for r in results if not r.passed]
        assert len(failed) >= 1
