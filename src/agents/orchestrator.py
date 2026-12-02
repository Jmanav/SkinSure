from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

import anthropic
import torch
from PIL import Image

from api.schemas.patient import PatientMetadata
from api.schemas.predictions import (
    ClinicalSummary,
    Predictions,
    ScreeningStatus,
    Severity,
    XAISummary,
)
from src.agents.circuit_breaker import CircuitBreaker
from src.agents.clinical_summarizer import summarize
from src.agents.severity_triage import triage
from src.agents.template_summary import build_template_summary
from src.agents.treatment_advisor import TreatmentAdvisorResult, advise
from src.guardrails.output_guards import run_all_guards
from src.observability.redaction import span_attributes
from src.observability.tracing import (
    SPAN_ENSEMBLE,
    SPAN_EXPLAINER,
    SPAN_QUALITY_GATE,
    SPAN_SCREENING,
    SPAN_SUMMARIZER,
    SPAN_TREATMENT,
    SPAN_TRIAGE,
    set_attrs,
    span,
)
from src.preprocessing.inference_transform import preprocess_image
from src.preprocessing.pipeline import preprocess
from src.utils.config import PreprocessingConfig

logger = logging.getLogger(__name__)

_summarizer_breaker = CircuitBreaker(failure_threshold=3, window_s=60.0, cooldown_s=120.0)

RECAPTURE_MESSAGE = (
    "We could not get a reliable result from this photo. Please retake it in good, even "
    "lighting, in focus, with the lesion filling most of the frame."
)


class Predictor(Protocol):
    """What the orchestrator needs from the ensemble (SkinEnsemble satisfies this)."""

    def predict(self, image_tensor: torch.Tensor) -> Predictions: ...


# (model-input tensor, predictions) -> XAISummary. Injected so the Grad-CAM implementation
# can live outside this module; there is deliberately no default.
Explainer = Callable[[torch.Tensor, Predictions], XAISummary]


class Retriever(Protocol):
    """What the orchestrator needs from the RAG retriever."""

    def retrieve(
        self, query: str, top_k: int = 5, condition_filter: str | None = None,
    ) -> list: ...


@dataclass(frozen=True)
class ScreeningResult:
    status: ScreeningStatus
    summary: ClinicalSummary | None = None       # None unless status is COMPLETED
    predictions: Predictions | None = None       # None when REJECTED
    xai: XAISummary | None = None
    messages: list[str] = field(default_factory=list)       # patient-readable: why rejected/blocked
    warnings: list[str] = field(default_factory=list)       # e.g. borderline blur
    triage_reasons: list[str] = field(default_factory=list)  # which safety rules fired (audit)
    escalated: bool = False
    degraded: bool = False
    summary_source: str = "llm"
    treatment_advice_allowed: bool = False
    treatment_info: TreatmentAdvisorResult | None = None


async def run_screening(
    image: Image.Image,
    patient: PatientMetadata,
    *,
    ensemble: Predictor,
    explainer: Explainer,
    client: anthropic.AsyncAnthropic | None = None,
    retriever: Retriever | None = None,
    preprocess_config: PreprocessingConfig | None = None,
    tracer: Any = None,
) -> ScreeningResult:
    """Image + metadata -> triaged clinical summary.

    Order: preprocess/quality gate -> ensemble -> explainer -> LLM summarizer -> triage.
    The LLM proposes; `triage` (plain Python) has the last word on severity and blocking.
    Model and explainer calls are blocking, so they run in a worker thread.

    `tracer` is optional and purely observational: with it None (the default) every
    `span()` here yields None and does nothing, so behaviour is byte-identical to an
    uninstrumented run. Spans wrap *decisions*, not functions -- `triage`'s rules_fired is
    the safety audit trail and is the reason this instrumentation exists at all.
    """
    with span(tracer, SPAN_SCREENING, span_attributes(patient)) as root:
        with span(tracer, SPAN_QUALITY_GATE) as gate:
            pre = preprocess(image, preprocess_config)
            # "warn" is a pass that carried warnings (borderline blur): a distinct outcome
            # from a clean pass, and the one worth watching for drift in capture quality.
            if not pre.quality.ok:
                decision = "reject"
            elif pre.quality.warnings:
                decision = "warn"
            else:
                decision = "pass"
            # Counts only: quality.reasons are patient-readable strings and stay off spans.
            set_attrs(gate, {
                "quality.ok": pre.quality.ok,
                "quality.decision": decision,
                "quality.reason_count": len(pre.quality.reasons),
                "quality.warning_count": len(pre.quality.warnings),
            })

        if not pre.quality.ok:
            logger.info("screening rejected by quality gate: %d reason(s)", len(pre.quality.reasons))
            set_attrs(root, {
                "screening.status": ScreeningStatus.REJECTED,
                "screening.escalated": False,
                "screening.treatment_advice_allowed": False,
            })
            return ScreeningResult(
                status=ScreeningStatus.REJECTED,
                messages=list(pre.quality.reasons),
                warnings=list(pre.quality.warnings),
            )

        tensor = preprocess_image(pre.image)
        with span(tracer, SPAN_ENSEMBLE) as sp_ensemble:
            predictions = await asyncio.to_thread(ensemble.predict, tensor)
            set_attrs(sp_ensemble, {
                "ensemble.primary_label": predictions.primary_label,
                "ensemble.primary_confidence": predictions.primary_confidence,
                "ensemble.secondary_label": predictions.secondary_label,
                "ensemble.secondary_confidence": predictions.secondary_confidence,
                "ensemble.agreement_score": predictions.agreement_score,
                # From the schema method, never re-derived: one definition of the thresholds.
                "ensemble.confidence_tier": predictions.confidence_tier(),
            })

        with span(tracer, SPAN_EXPLAINER) as sp_xai:
            xai = await asyncio.to_thread(explainer, tensor, predictions)
            set_attrs(sp_xai, {
                "xai.focus_description": xai.focus_description,
                "xai.boundary_alignment": xai.boundary_alignment,
                "xai.artifact_flag": xai.artifact_flag,
            })

        summary_source = "llm"
        degraded = False
        with span(tracer, SPAN_SUMMARIZER) as sp_sum:
            if _summarizer_breaker.allow():
                try:
                    proposed = await asyncio.wait_for(
                        summarize(predictions, patient, xai, client=client),
                        timeout=30.0,
                    )
                    _summarizer_breaker.record_success()
                    guards = run_all_guards(
                        proposed, predictions,
                        patient_name=patient.patient_name,
                        patient_id=patient.patient_id,
                    )
                    failed = [g for g in guards if not g.passed]
                    if failed:
                        reasons = "; ".join(g.reason for g in failed)
                        logger.warning("output guards failed (%s), using template fallback", reasons)
                        proposed = build_template_summary(predictions, xai)
                        summary_source = "template"
                        degraded = True
                except (Exception,) as exc:
                    logger.warning("summarizer failed (%s), using template fallback", exc)
                    _summarizer_breaker.record_failure()
                    proposed = build_template_summary(predictions, xai)
                    summary_source = "template"
                    degraded = True
            else:
                logger.info("summarizer circuit open, using template fallback")
                proposed = build_template_summary(predictions, xai)
                summary_source = "template"
                degraded = True
            set_attrs(sp_sum, {
                "summarizer.severity_suggested": proposed.severity,
                "summarizer.confidence_level": proposed.confidence_level,
                "summarizer.recapture_needed": proposed.recapture_needed,
                "summarizer.immediate_referral": proposed.immediate_referral,
                "summarizer.source": summary_source,
                "summarizer.degraded": degraded,
            })

        with span(tracer, SPAN_TRIAGE) as sp_triage:
            result = triage(predictions, proposed, patient)
            # The safety audit: before/after together are what prove the invariant that
            # rules only escalate or block, never downgrade.
            set_attrs(sp_triage, {
                "triage.rules_fired": result.reasons,
                "triage.severity_before": proposed.severity,
                "triage.severity_after": result.summary.severity,
                "triage.escalated": result.escalated,
                "triage.blocked": result.blocked,
            })

        logger.info(
            "screening done: primary=%s blocked=%s escalated=%s rules=%s",
            predictions.primary_label.value, result.blocked, result.escalated, result.reasons,
        )

        if result.blocked:
            # No `screening.final_severity`: a blocked result withholds the summary from
            # the caller, so publishing a severity for it would describe a verdict that was
            # never shown. `triage.severity_after` is on the triage span for auditors.
            set_attrs(root, {
                "screening.status": ScreeningStatus.BLOCKED,
                "screening.escalated": result.escalated,
                "screening.treatment_advice_allowed": False,
            })
            return ScreeningResult(
                status=ScreeningStatus.BLOCKED,
                predictions=predictions,
                xai=xai,
                messages=[RECAPTURE_MESSAGE],
                warnings=list(pre.quality.warnings),
                triage_reasons=result.reasons,
            )

        final = result.summary
        advice_allowed = (
            final.severity is not Severity.URGENT
            and not final.immediate_referral
            and not final.recapture_needed
        )

        treatment_info: TreatmentAdvisorResult | None = None
        if advice_allowed and retriever is not None:
            with span(tracer, SPAN_TREATMENT) as sp_treat:
                try:
                    condition = predictions.primary_label.value
                    query = f"{condition} treatment guidelines skin of colour"
                    chunks = await asyncio.to_thread(
                        retriever.retrieve, query, 5, condition,
                    )
                    retrieved = [
                        {"text": c.text, "source": c.metadata.get("source", "unknown"), "metadata": c.metadata}
                        for c in chunks
                    ]
                    treatment_info = await asyncio.wait_for(
                        advise(predictions, final, retrieved, client=client),
                        timeout=30.0,
                    )
                    set_attrs(sp_treat, {
                        "treatment.chunks_retrieved": len(retrieved),
                        "treatment.sources_used": len(treatment_info.sources_used),
                        "treatment.success": True,
                    })
                except Exception as exc:
                    logger.warning("treatment advisor failed (%s), skipping", exc)
                    set_attrs(sp_treat, {
                        "treatment.success": False,
                        "treatment.error_type": type(exc).__name__,
                    })

        set_attrs(root, {
            "screening.status": ScreeningStatus.COMPLETED,
            "screening.escalated": result.escalated,
            "screening.treatment_advice_allowed": advice_allowed,
            "screening.final_severity": final.severity,
        })
        return ScreeningResult(
            status=ScreeningStatus.COMPLETED,
            summary=final,
            predictions=predictions,
            xai=xai,
            warnings=list(pre.quality.warnings),
            triage_reasons=result.reasons,
            escalated=result.escalated,
            degraded=degraded,
            summary_source=summary_source,
            treatment_advice_allowed=advice_allowed,
            treatment_info=treatment_info,
        )
