"""Tests that the treatment advisor is wired into the orchestrator correctly."""
import asyncio
import json

import numpy as np
import pytest
from helpers import FakeClient, llm_json
from PIL import Image

from api.schemas.predictions import DiseaseClass, ScreeningStatus, Severity
from src.agents.orchestrator import ScreeningResult, run_screening


class FakeEnsemble:
    def __init__(self, predictions):
        self.predictions = predictions

    def predict(self, tensor):
        return self.predictions


class FakeExplainer:
    def __init__(self, xai):
        self.xai = xai

    def __call__(self, tensor, predictions):
        return self.xai


class FakeRetrievedChunk:
    def __init__(self, chunk_id, text, metadata, score):
        self.chunk_id = chunk_id
        self.text = text
        self.metadata = metadata
        self.score = score


class FakeRetriever:
    """Returns canned chunks without needing ChromaDB or sentence-transformers."""

    def __init__(self, chunks=None):
        self.chunks = chunks or [
            FakeRetrievedChunk(
                "guide-eczema-overview",
                "Eczema is a chronic inflammatory skin condition.",
                {"source": "BAD Guidelines", "condition": "Eczema"},
                0.85,
            ),
        ]
        self.calls = []

    def retrieve(self, query, top_k=5, condition_filter=None):
        self.calls.append({"query": query, "top_k": top_k, "condition_filter": condition_filter})
        return self.chunks


def _noise_image():
    rng = np.random.default_rng(0)
    return Image.fromarray(rng.integers(0, 255, (256, 256, 3), dtype=np.uint8))


def _treatment_json():
    return json.dumps({
        "general_info": "Eczema is a common condition managed with emollients.",
        "common_treatments": ["Emollients", "Consult dermatologist"],
        "when_to_see_doctor": "If symptoms worsen or don't improve with basic care.",
        "sources_used": ["BAD Guidelines"],
        "disclaimer": "This is general information only. Please consult a dermatologist.",
    })


def _screen(predictions, patient, xai, retriever=None, llm_responses=None):
    """Run screening with a two-call fake client: first call for summarizer, second for treatment."""
    if llm_responses is None:
        llm_responses = [llm_json(), _treatment_json()]

    class MultiResponseClient:
        def __init__(self):
            from types import SimpleNamespace
            self._idx = 0
            self._responses = llm_responses
            self.messages = SimpleNamespace(create=self._create)

        async def _create(self, **kwargs):
            from types import SimpleNamespace
            text = self._responses[min(self._idx, len(self._responses) - 1)]
            self._idx += 1
            return SimpleNamespace(
                content=[SimpleNamespace(type="text", text=text)],
                usage=SimpleNamespace(input_tokens=100, output_tokens=50,
                                     cache_read_input_tokens=0, cache_creation_input_tokens=0),
            )

    return asyncio.run(run_screening(
        _noise_image(),
        patient,
        ensemble=FakeEnsemble(predictions),
        explainer=FakeExplainer(xai),
        client=MultiResponseClient(),
        retriever=retriever,
    ))


def test_treatment_info_returned_when_advice_allowed(make_predictions, make_patient, make_xai):
    """Non-urgent eczema screening with a retriever should return treatment info."""
    retriever = FakeRetriever()
    result = _screen(make_predictions(), make_patient(), make_xai(), retriever=retriever)

    assert result.status is ScreeningStatus.COMPLETED
    assert result.treatment_advice_allowed is True
    assert result.treatment_info is not None
    assert result.treatment_info.general_info != ""
    assert len(result.treatment_info.sources_used) > 0


def test_retriever_called_with_condition(make_predictions, make_patient, make_xai):
    retriever = FakeRetriever()
    _screen(make_predictions(), make_patient(), make_xai(), retriever=retriever)

    assert len(retriever.calls) == 1
    call = retriever.calls[0]
    assert "Eczema" in call["query"]
    assert call["condition_filter"] == "Eczema"


def test_no_treatment_info_when_urgent(make_predictions, make_patient, make_xai):
    """Melanoma → urgent → treatment_advice_allowed=False → no treatment advisor call."""
    preds = make_predictions(
        primary_label=DiseaseClass.MELANOMA,
        primary_confidence=0.7,
        secondary_label=DiseaseClass.KERATOSIS,
    )
    retriever = FakeRetriever()
    result = _screen(
        preds, make_patient(), make_xai(), retriever=retriever,
        llm_responses=[
            llm_json(severity="routine", summary="The screening suggests melanoma."),
            _treatment_json(),
        ],
    )

    assert result.summary.severity is Severity.URGENT
    assert result.treatment_advice_allowed is False
    assert result.treatment_info is None
    assert len(retriever.calls) == 0


def test_no_treatment_info_without_retriever(make_predictions, make_patient, make_xai):
    """When no retriever is configured, treatment_info is None even if advice is allowed."""
    result = asyncio.run(run_screening(
        _noise_image(),
        make_patient(),
        ensemble=FakeEnsemble(make_predictions()),
        explainer=FakeExplainer(make_xai()),
        client=FakeClient(llm_json()),
        retriever=None,
    ))

    assert result.treatment_advice_allowed is True
    assert result.treatment_info is None


def test_treatment_advisor_failure_is_non_fatal(make_predictions, make_patient, make_xai):
    """If the treatment advisor LLM call fails, the screening still completes."""
    retriever = FakeRetriever()
    result = _screen(
        make_predictions(), make_patient(), make_xai(), retriever=retriever,
        llm_responses=[llm_json(), "not valid json at all"],
    )

    assert result.status is ScreeningStatus.COMPLETED
    assert result.treatment_advice_allowed is True
    # treatment_info should still be present (with fallback content from the advisor's
    # JSON parse failure handler)
    assert result.treatment_info is not None
