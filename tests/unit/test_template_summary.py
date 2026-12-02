"""Tests for the deterministic template summary fallback."""
import pytest

from api.schemas.predictions import (
    BoundaryAlignment,
    ConfidenceLevel,
    DiseaseClass,
    FocusRegion,
    Predictions,
    Severity,
    XAISummary,
)
from src.agents.template_summary import build_template_summary


def _preds(
    primary=DiseaseClass.ECZEMA,
    primary_conf=0.72,
    secondary=DiseaseClass.TINEA,
    secondary_conf=0.15,
    agreement=0.67,
) -> Predictions:
    return Predictions(
        primary_label=primary,
        primary_confidence=primary_conf,
        secondary_label=secondary,
        secondary_confidence=secondary_conf,
        agreement_score=agreement,
    )


def _xai(artifact=False) -> XAISummary:
    return XAISummary(
        focus_description=FocusRegion.ARTIFACT if artifact else FocusRegion.LESION_CENTRE,
        boundary_alignment=BoundaryAlignment.GOOD,
        artifact_flag=artifact,
    )


class TestTemplateSummaryBasic:
    def test_benign_returns_monitor(self):
        result = build_template_summary(_preds(), _xai())
        assert result.severity == Severity.MONITOR
        assert not result.immediate_referral

    def test_melanoma_returns_urgent(self):
        result = build_template_summary(
            _preds(primary=DiseaseClass.MELANOMA, secondary=DiseaseClass.ECZEMA),
            _xai(),
        )
        assert result.severity == Severity.URGENT
        assert result.immediate_referral

    def test_bcc_returns_urgent(self):
        result = build_template_summary(
            _preds(primary=DiseaseClass.BASAL_CELL_CARCINOMA, secondary=DiseaseClass.ECZEMA),
            _xai(),
        )
        assert result.severity == Severity.URGENT
        assert result.immediate_referral

    def test_never_returns_routine(self):
        for cls in DiseaseClass:
            other = DiseaseClass.ECZEMA if cls != DiseaseClass.ECZEMA else DiseaseClass.TINEA
            result = build_template_summary(
                _preds(primary=cls, secondary=other), _xai()
            )
            assert result.severity != Severity.ROUTINE, f"{cls} produced routine"


class TestTemplateSummaryArtifact:
    def test_artifact_flag_triggers_recapture(self):
        result = build_template_summary(_preds(), _xai(artifact=True))
        assert result.recapture_needed

    def test_artifact_downgrades_confidence(self):
        result = build_template_summary(
            _preds(agreement=1.0), _xai(artifact=True)
        )
        assert result.confidence_level != ConfidenceLevel.HIGH


class TestTemplateSummaryLowAgreement:
    def test_low_agreement_adds_caveat(self):
        result = build_template_summary(
            _preds(agreement=0.33), _xai()
        )
        assert any("disagreement" in c.lower() for c in result.confidence_caveats)

    def test_low_agreement_confidence_is_low(self):
        result = build_template_summary(
            _preds(agreement=0.33), _xai()
        )
        assert result.confidence_level == ConfidenceLevel.LOW


class TestTemplateSummaryNoXai:
    def test_works_without_xai(self):
        result = build_template_summary(_preds(), None)
        assert result.severity in (Severity.MONITOR, Severity.URGENT)
        assert not result.recapture_needed


class TestTemplateSummaryValidation:
    def test_urgent_has_immediate_referral(self):
        """ClinicalSummary validator requires urgent -> immediate_referral."""
        for cls in DiseaseClass:
            other = DiseaseClass.ECZEMA if cls != DiseaseClass.ECZEMA else DiseaseClass.TINEA
            result = build_template_summary(
                _preds(primary=cls, secondary=other), _xai()
            )
            if result.severity == Severity.URGENT:
                assert result.immediate_referral
