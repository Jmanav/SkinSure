"""Treatment advisor: RAG-augmented agent that provides cited treatment guidance.

Only runs when ``treatment_advice_allowed=True`` (the screening completed with
non-urgent, non-referral severity). Uses retrieved medical guidelines to produce
grounded, cited recommendations. Never prescribes — always frames advice as
"consult a dermatologist" with supporting information.

This is the first SkinSure agent that uses retrieval (RAG). The summarizer is a
pure prompted workflow; this one has access to a knowledge base.
"""
from __future__ import annotations

import json
import logging
import os
from typing import Any

import anthropic

from api.schemas.predictions import ClinicalSummary, DiseaseClass, Predictions
from src.utils.config import get_settings

logger = logging.getLogger(__name__)

SKINSURE_API_KEY_ENV = "SKINSURE_API_KEY"

_SYSTEM_PROMPT = """\
You are a treatment information assistant for SkinSure. You provide general \
educational information about skin conditions based on published medical guidelines. \
You NEVER prescribe, diagnose, or recommend specific treatments for a patient.

Rules:
- You provide general information only, always with "consult a dermatologist" framing.
- You MUST cite your sources using [Source: <source_name>] after each factual claim.
- If the retrieved references do not contain relevant information, say so honestly. \
Do NOT make up or hallucinate information.
- Keep the language simple and patient-friendly.
- Do NOT mention drug dosages or specific prescription medications.

Respond with a single JSON object:
{
  "general_info": string,
  "common_treatments": [string],
  "when_to_see_doctor": string,
  "sources_used": [string],
  "disclaimer": string
}"""


def _build_context(
    predictions: Predictions,
    summary: ClinicalSummary,
    retrieved_chunks: list[dict[str, Any]],
) -> str:
    """Format inputs + retrieved knowledge for the LLM."""
    refs = ""
    for i, chunk in enumerate(retrieved_chunks, 1):
        source = chunk.get("source", "unknown")
        refs += f"\n--- Reference {i} [Source: {source}] ---\n{chunk['text']}\n"

    return (
        f"CONDITION: {predictions.primary_label.value}\n"
        f"CONFIDENCE: {predictions.primary_confidence:.0%}\n"
        f"SEVERITY: {summary.severity.value}\n"
        f"\nRETRIEVED MEDICAL REFERENCES:{refs if refs else ' None available.'}\n"
    )


class TreatmentAdvisorResult:
    __slots__ = ("general_info", "common_treatments", "when_to_see_doctor",
                 "sources_used", "disclaimer", "raw")

    def __init__(self, data: dict[str, Any]) -> None:
        self.general_info = data.get("general_info", "")
        self.common_treatments = data.get("common_treatments", [])
        self.when_to_see_doctor = data.get("when_to_see_doctor", "")
        self.sources_used = data.get("sources_used", [])
        self.disclaimer = data.get("disclaimer",
            "This is general information only. Please consult a dermatologist.")
        self.raw = data


async def advise(
    predictions: Predictions,
    summary: ClinicalSummary,
    retrieved_chunks: list[dict[str, Any]],
    *,
    client: anthropic.AsyncAnthropic | None = None,
) -> TreatmentAdvisorResult:
    """Generate treatment guidance using RAG.

    Args:
        predictions: ensemble predictions.
        summary: the clinical summary from the screening.
        retrieved_chunks: list of dicts with 'text', 'source', 'metadata' keys.
        client: injectable Anthropic client (fake for tests).
    """
    cfg = get_settings().agents.summarizer
    client = client or anthropic.AsyncAnthropic(api_key=os.environ[SKINSURE_API_KEY_ENV])

    response = await client.messages.create(
        model=cfg.model,
        max_tokens=cfg.max_tokens,
        output_config={"effort": cfg.effort},
        system=_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": _build_context(predictions, summary, retrieved_chunks)}],
    )

    raw = "".join(block.text for block in response.content if block.type == "text").strip()
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError) as exc:
        logger.warning("treatment advisor JSON parse failed: %s", exc)
        data = {
            "general_info": f"Information about {predictions.primary_label.value} could not be generated.",
            "common_treatments": [],
            "when_to_see_doctor": "Please consult a dermatologist for professional advice.",
            "sources_used": [],
            "disclaimer": "This is general information only. Please consult a dermatologist.",
        }

    return TreatmentAdvisorResult(data)
