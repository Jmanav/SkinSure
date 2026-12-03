from __future__ import annotations

import asyncio
import hashlib
import io
import logging
import os
import re
import subprocess
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import anthropic
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image, UnidentifiedImageError
from pydantic import ValidationError

from api.data.feedback import FeedbackRecord, InMemoryFeedbackStore
from api.data.history import HistoryRecord, InMemoryHistoryStore
from api.logging_config import configure_logging
from api.middleware.auth import CognitoAuth, get_current_user
from api.middleware.rate_limiter import InMemoryRateLimiter
from api.schemas.feedback import FeedbackRequest, FeedbackResponse
from api.schemas.patient import PatientMetadata
from api.schemas.predictions import (
    ClinicalSummary,
    ConfidenceLevel,
    DiseaseClass,
    Predictions,
    ScreeningStatus,
    Severity,
)
from api.schemas.responses import HealthResponse, PredictResponse, TreatmentInfo, TreatmentInfoRequest
from src.agents.orchestrator import Explainer, Predictor, Retriever, run_screening
from src.agents.treatment_advisor import TreatmentAdvisorResult, advise
from src.explainability.explainer import GradCamExplainer
from src.guardrails.input_guards import (
    MAX_LOCATION_CHARS,
    MAX_NAME_CHARS,
    sanitize_medical_history,
    sanitize_short_field,
)
from src.observability.tracing import configure_tracing, get_tracer
from src.utils.config import get_observability_config

logger = logging.getLogger(__name__)

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
_UNSET = object()

REQUEST_ID_HEADER = "X-Request-ID"
MAX_REQUEST_ID_LEN = 128
# Full-match allowlist, not a sanitiser. A sanitiser has to decide what to keep, and
# every "strip the bad bytes" rule is one missed codepoint away from putting CR, LF or
# NUL into a response header or a log line (header splitting / log forging). Replacing
# the whole value instead makes that structurally impossible: anything outside this set
# never reaches a header or a log at all. The set is deliberately narrower than RFC 7230
# token chars -- uuid4().hex, ULIDs and the id formats gateways emit all fit, and a
# caller using something exotic loses correlation, not the request.
_REQUEST_ID_RE = re.compile(r"\A[A-Za-z0-9_-]{1,%d}\Z" % MAX_REQUEST_ID_LEN)


def _resolve_request_id(incoming: str | None) -> str:
    """Reuse a caller's request id when it is safe to echo, otherwise mint a fresh one.

    Reuse is what lets a gateway or client correlate its own log line with ours. A
    rejected value is replaced rather than 400'd: the id is diagnostic metadata, and
    failing a clinical screening request over a malformed trace header would trade a
    real outcome for a cosmetic one.
    """
    if incoming is not None and _REQUEST_ID_RE.match(incoming):
        return incoming
    return uuid.uuid4().hex


class RequestIDMiddleware:
    """Attach a request id to every request and echo it on every response.

    Written as raw ASGI rather than with `@app.middleware("http")` because the header is
    set at the `send` boundary: every response the app produces -- 200, the 422 from the
    metadata gate, the 400/413 upload guards, the 503 with no explainer, the router's own
    404 -- goes through one line of code, instead of each handler remembering to add it.

    It does NOT cover an *unhandled* exception. Starlette hardcodes
    `ServerErrorMiddleware` outside the user middleware stack and that 500 is written to
    its `send`, not ours, no matter how this middleware is installed. The
    `Exception` handler in `create_app` covers that case using the id this middleware has
    already put on the scope; verified by test, since the alternative is that the only
    uncorrelated response is the worst failure we have.

    The id is stashed on `request.state` (via the raw ASGI scope, which is the dict
    `Request.state` reads) so handlers and log records reach it without plumbing it
    through signatures.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        incoming = None
        for name, value in scope.get("headers", ()):
            if name.lower() == b"x-request-id":
                # latin-1 is the HTTP header wire encoding; never raises, so a
                # non-UTF-8 header cannot 500 the request before validation sees it.
                incoming = value.decode("latin-1")
                break

        request_id = _resolve_request_id(incoming)
        scope.setdefault("state", {})["request_id"] = request_id

        async def send_with_id(message):
            if message["type"] == "http.response.start":
                # REPLACE, don't append. If a handler sets X-Request-ID itself the naive
                # append emits the header twice (verified: two values on one response),
                # and a duplicated correlation header is worse than a wrong one -- whoever
                # reads the log cannot tell which value the client actually saw. No handler
                # does this today, so this is a latent trap rather than a live bug; drop
                # any existing copy first so there is exactly one, always ours.
                headers = [
                    (name, value)
                    for name, value in message.get("headers", ())
                    if name.lower() != b"x-request-id"
                ]
                headers.append((b"x-request-id", request_id.encode("ascii")))
                message["headers"] = headers
            await send(message)

        await self.app(scope, receive, send_with_id)


def _git_sha() -> str:
    from_env = os.environ.get("GIT_SHA")
    if from_env:
        return from_env
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
        )
    except Exception:
        return "unknown"


def _prompt_version() -> str:
    try:
        from src.agents.clinical_summarizer import _SYSTEM_PROMPT

        return hashlib.sha256(_SYSTEM_PROMPT.encode()).hexdigest()[:8]
    except Exception:
        return "unknown"


def _load_ensemble() -> Predictor:
    from src.models.ensemble import SkinEnsemble
    from src.utils.config import get_checkpoint_paths, get_model_config

    w = get_model_config().weights
    return SkinEnsemble(
        get_checkpoint_paths(), weights=(w["efficientnet"], w["convnext"], w["swin"])
    )


def _load_retriever():
    """Build a HybridRetriever from the persisted ChromaDB store, or None if RAG deps missing."""
    try:
        from src.rag.store import RagStore
        from src.rag.retriever import HybridRetriever

        store = RagStore()
        if store.count == 0:
            logger.info("RAG store is empty; treatment advisor will be unavailable")
            return None
        retriever = HybridRetriever(store)
        logger.info("RAG retriever loaded with %d chunks", store.count)
        return retriever
    except ImportError:
        logger.info("RAG dependencies not installed; treatment advisor disabled")
        return None
    except Exception as exc:
        logger.warning("failed to load RAG retriever: %s", exc)
        return None


def create_app(
    ensemble: Predictor | None = None,
    explainer: Explainer | None = None,
    client: anthropic.AsyncAnthropic | None = None,
    retriever: object | None = _UNSET,
    rate_limiter: object | None = None,
    history_store: object | None = None,
) -> FastAPI:
    """Build the app. Dependencies are injectable so tests never load checkpoints or call the API.

    `explainer` defaults to `GradCamExplainer` when the ensemble is a real `SkinEnsemble`.
    If no explainer can be built, /predict answers 503 rather than inventing explainability
    data for a clinical summary.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        load_dotenv(override=True)
        env = os.environ.get("SKINSURE_ENV", "development")
        configure_logging(json_output=(env != "development"))
        obs_cfg = get_observability_config()
        provider = configure_tracing(obs_cfg.exporter, service_name=obs_cfg.service_name)
        app.state.tracer = get_tracer(provider)
        loaded = ensemble or await asyncio.to_thread(_load_ensemble)
        app.state.ensemble = loaded
        if explainer is None and hasattr(loaded, "backbones"):
            app.state.explainer = GradCamExplainer(loaded)
        else:
            app.state.explainer = explainer
        app.state.client = client
        app.state.retriever = _load_retriever() if retriever is _UNSET else retriever

        pool_id = os.environ.get("COGNITO_USER_POOL_ID", "")
        client_id_env = os.environ.get("COGNITO_CLIENT_ID", "")
        region = os.environ.get("COGNITO_REGION", "ap-south-1")
        if pool_id and client_id_env:
            app.state.auth = CognitoAuth(region, pool_id, client_id_env)
        else:
            app.state.auth = None
            logger.warning("COGNITO_USER_POOL_ID or COGNITO_CLIENT_ID not set; auth disabled")

        app.state.rate_limiter = rate_limiter if rate_limiter is not None else InMemoryRateLimiter()
        app.state.history_store = history_store if history_store is not None else InMemoryHistoryStore()
        app.state.feedback_store = InMemoryFeedbackStore()

        yield
        if provider is not None:
            provider.shutdown()

    app = FastAPI(
        title="SkinSure",
        version="0.1.0",
        description=(
            "AI-powered skin disease screening API for Indian skin tones "
            "(Fitzpatrick IV–VI). Combines a 3-backbone deep learning ensemble, "
            "Grad-CAM explainability, and an agentic clinical summarizer to guide "
            "patients from image capture to care."
        ),
        lifespan=lifespan,
    )
    app.add_middleware(RequestIDMiddleware)

    @app.exception_handler(Exception)
    async def unhandled_error(request: Request, exc: Exception) -> JSONResponse:
        """Carry the id onto the one response the middleware provably cannot reach.

        Starlette hardcodes `ServerErrorMiddleware` *outside* the user middleware stack
        (`build_middleware_stack`), and it writes the 500 to its own `send`, not ours --
        so without this handler an unhandled exception is the single response with no
        `X-Request-ID`, which is precisely the response someone files a complaint about.
        Registering a handler for `Exception` makes it this function's response instead,
        and the id is still on the scope because the middleware wrote it before the
        request ever reached a handler. Starlette re-raises afterwards either way, so the
        server still logs the traceback; only the client-visible body is ours. Status and
        body deliberately match Starlette's bare 500 -- no detail, since an exception
        message here could carry patient data.
        """
        request_id = getattr(request.state, "request_id", None)
        # The id plus the exception type only -- no traceback and no `str(exc)`. Starlette
        # re-raises, so the server logs the full traceback anyway; repeating it here would
        # double every 500 in the log, and an exception message can carry patient data.
        logger.error(
            "unhandled error (request_id=%s, error_type=%s)",
            request_id or "unknown",
            type(exc).__qualname__,
        )
        headers = {REQUEST_ID_HEADER: request_id} if request_id else None
        return JSONResponse(
            {"detail": "Internal Server Error"}, status_code=500, headers=headers
        )

    @app.get(
        "/health",
        response_model=HealthResponse,
        summary="Service health check",
        description="Returns service status, explainer readiness, and release identifiers.",
        tags=["Operations"],
    )
    async def health(request: Request) -> dict:
        return {
            "status": "ok",
            "explainer_ready": request.app.state.explainer is not None,
            "release_id": {
                "git_sha": _git_sha(),
                "prompt_version": _prompt_version(),
            },
        }

    @app.post(
        "/predict",
        response_model=PredictResponse,
        summary="Screen a skin lesion",
        description=(
            "Upload a skin lesion image with patient metadata for AI screening. "
            "Returns ensemble predictions, Grad-CAM explainability, a clinical summary, "
            "and optional treatment advice."
        ),
        tags=["Screening"],
        responses={
            400: {"description": "Uploaded file is not a valid image"},
            413: {"description": "Image exceeds 10 MB size limit"},
            422: {"description": "Invalid patient metadata (e.g. Fitzpatrick type outside IV–VI)"},
            502: {"description": "Clinical summarizer failed"},
            503: {"description": "Explainability module not configured"},
        },
    )
    async def predict(
        request: Request,
        image: UploadFile = File(...),
        metadata: str = Form(..., description="PatientMetadata as a JSON string"),
        user_id: str = Depends(get_current_user),
    ) -> PredictResponse:
        state = request.app.state
        if state.explainer is None:
            raise HTTPException(503, "Explainability module is not configured on this server.")

        rl = state.rate_limiter
        if not await rl.check_user_limit(user_id):
            raise HTTPException(429, "Daily screening limit reached (5 per day). Please try again tomorrow.")

        try:
            patient = PatientMetadata.model_validate_json(metadata)
        except ValidationError as exc:
            # includes the Fitzpatrick IV-VI gate; errors describe fields, not the raw input
            raise HTTPException(
                422,
                detail=exc.errors(include_input=False, include_url=False, include_context=False),
            )

        updates: dict = {}
        name_result = sanitize_short_field(patient.patient_name, MAX_NAME_CHARS)
        if name_result.text != patient.patient_name:
            updates["patient_name"] = name_result.text
        if patient.patient_location:
            loc_result = sanitize_short_field(patient.patient_location, MAX_LOCATION_CHARS)
            if loc_result.text != patient.patient_location:
                updates["patient_location"] = loc_result.text
        if patient.medical_history:
            sanitised, _flags = sanitize_medical_history(patient.medical_history)
            updates["medical_history"] = sanitised
        if updates:
            patient = patient.model_copy(update=updates)

        data = await image.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, f"Image exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")
        try:
            pil = Image.open(io.BytesIO(data))
            pil.load()
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
            raise HTTPException(400, "Could not read the uploaded file as an image.")

        try:
            result = await run_screening(
                pil,
                patient,
                ensemble=state.ensemble,
                explainer=state.explainer,
                client=state.client,
                retriever=state.retriever,
                tracer=state.tracer,
            )
        except (ValueError, anthropic.APIError):
            # parse/schema failure or upstream LLM error; details (incl. raw output) stay in logs.
            # The request id goes in the message so a user complaint ("it failed, here is
            # the id my client showed") maps to this line -- the id is the only handle,
            # since nothing patient-identifying may be logged.
            logger.exception(
                "summarizer failed (request_id=%s)",
                getattr(request.state, "request_id", "unknown"),
            )
            raise HTTPException(502, "The summary service failed; please try again.")

        completed = result.status is ScreeningStatus.COMPLETED

        await rl.increment_user(user_id)
        if not result.degraded:
            await rl.increment_claude()

        if completed and result.predictions is not None:
            record = HistoryRecord(
                record_id=getattr(request.state, "request_id", uuid.uuid4().hex),
                user_id=user_id,
                created_at=datetime.now(timezone.utc).isoformat(),
                condition=result.predictions.primary_label.value,
                severity=result.summary.severity.value if result.summary else "unknown",
                confidence=result.predictions.primary_confidence,
                degraded=result.degraded,
            )
            try:
                await state.history_store.save(record, data)
            except Exception:
                logger.warning("Failed to save history record", exc_info=True)

        ti = None
        if result.treatment_info is not None:
            ti = TreatmentInfo(
                general_info=result.treatment_info.general_info,
                common_treatments=result.treatment_info.common_treatments,
                when_to_see_doctor=result.treatment_info.when_to_see_doctor,
                sources_used=result.treatment_info.sources_used,
                disclaimer=result.treatment_info.disclaimer,
            )
        return PredictResponse(
            status=result.status,
            summary=result.summary,
            predictions=result.predictions if completed else None,
            messages=result.messages,
            warnings=result.warnings,
            escalated=result.escalated,
            degraded=result.degraded,
            treatment_advice_allowed=result.treatment_advice_allowed,
            treatment_info=ti,
        )

    @app.post(
        "/treatment-info",
        response_model=TreatmentInfo,
        summary="Look up treatment information",
        description=(
            "Retrieve RAG-augmented treatment information for a given condition and severity. "
            "Rejects urgent-severity conditions — consult a dermatologist instead."
        ),
        tags=["Screening"],
        responses={
            422: {"description": "Urgent severity not allowed, or invalid condition"},
            502: {"description": "Retrieval or advisory service failed"},
            503: {"description": "Treatment information service not configured"},
        },
    )
    async def treatment_info(
        request: Request,
        body: TreatmentInfoRequest,
        user_id: str = Depends(get_current_user),
    ) -> TreatmentInfo:
        state = request.app.state
        retriever: Retriever | None = getattr(state, "retriever", None)
        if retriever is None:
            raise HTTPException(503, "Treatment information service is not configured.")

        if body.severity is Severity.URGENT:
            raise HTTPException(
                422,
                "Treatment information is not available for urgent-severity conditions. "
                "Please consult a dermatologist immediately.",
            )

        condition = body.condition.value
        query = f"{condition} treatment guidelines skin of colour"
        try:
            chunks = await asyncio.to_thread(retriever.retrieve, query, 5, condition)
        except Exception:
            logger.exception("retriever failed for /treatment-info")
            raise HTTPException(502, "Retrieval service failed; please try again.")

        retrieved = [
            {"text": c.text, "source": c.metadata.get("source", "unknown"), "metadata": c.metadata}
            for c in chunks
        ]

        all_conditions = list(DiseaseClass)
        fallback_secondary = next(c for c in all_conditions if c != body.condition)
        stub_preds = Predictions(
            primary_label=body.condition,
            primary_confidence=1.0,
            secondary_label=fallback_secondary,
            secondary_confidence=0.0,
            agreement_score=1.0,
            per_model={},
        )
        stub_summary = ClinicalSummary(
            summary=f"Looking up information for {condition}.",
            severity=body.severity,
            confidence_level=ConfidenceLevel.HIGH,
            recommended_action="Consult a dermatologist.",
            immediate_referral=False,
            recapture_needed=False,
        )

        try:
            result = await asyncio.wait_for(
                advise(stub_preds, stub_summary, retrieved, client=state.client),
                timeout=30.0,
            )
        except Exception:
            logger.exception("treatment advisor failed for /treatment-info")
            raise HTTPException(502, "Treatment advisory service failed; please try again.")

        return TreatmentInfo(
            general_info=result.general_info,
            common_treatments=result.common_treatments,
            when_to_see_doctor=result.when_to_see_doctor,
            sources_used=result.sources_used,
            disclaimer=result.disclaimer,
        )

    @app.get("/history")
    async def get_history(
        request: Request,
        user_id: str = Depends(get_current_user),
        limit: int = 50,
    ) -> list[HistoryRecord]:
        store = request.app.state.history_store
        return await store.list_records(user_id, limit=min(limit, 100))

    @app.delete("/me/data")
    async def delete_my_data(
        request: Request,
        user_id: str = Depends(get_current_user),
    ) -> dict:
        store = request.app.state.history_store
        count = await store.delete_user_data(user_id)
        return {"deleted_records": count, "user_id": user_id}

    @app.post("/feedback", response_model=FeedbackResponse)
    async def submit_feedback(
        request: Request,
        body: FeedbackRequest,
    ) -> FeedbackResponse:
        record = FeedbackRecord(
            feedback_id=uuid.uuid4().hex,
            request_id=body.request_id,
            user_id="anonymous",
            rating=body.rating,
            comment=body.comment,
            created_at=datetime.now(timezone.utc).isoformat(),
            version=_git_sha(),
        )
        await request.app.state.feedback_store.save(record)
        return FeedbackResponse(request_id=body.request_id)

    return app


app = create_app()
