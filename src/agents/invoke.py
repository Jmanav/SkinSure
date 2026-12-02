"""Single execution choke-point for all LLM agent calls.

Every agent call in SkinSure goes through ``invoke_agent``. This centralises:
client construction, circuit-breaker gating, timeout, tracing spans, response
extraction, parsing, post-processing, fallback, and error logging — so individual
agent modules only declare *what* they need (via ``AgentSpec``), not *how* to call.
"""
from __future__ import annotations

import asyncio
import logging
import os
from typing import Any

import anthropic

from src.agents.circuit_breaker import CircuitBreaker
from src.agents.spec import AgentSpec
from src.observability.tracing import set_attrs, span
from src.utils.config import get_settings

logger = logging.getLogger(__name__)

SKINSURE_API_KEY_ENV = "SKINSURE_API_KEY"

_breaker = CircuitBreaker(failure_threshold=3, window_s=60.0, cooldown_s=120.0)


def _extract_text(response: Any) -> str:
    return "".join(
        block.text for block in response.content if block.type == "text"
    ).strip()


async def invoke_agent(
    spec: AgentSpec,
    inputs: dict[str, Any],
    *,
    client: anthropic.AsyncAnthropic | None = None,
    tracer: Any = None,
) -> Any:
    """Call an LLM agent described by *spec* and return its parsed result.

    Parameters:
        spec: declarative description of the agent.
        inputs: keyword arguments forwarded to ``spec.build_context``,
            ``spec.post_process`` and ``spec.fallback``.
        client: injectable Anthropic client (fake for tests).
        tracer: optional OpenTelemetry tracer.

    Returns:
        The parsed (and optionally post-processed) agent result.

    Raises:
        ValueError: when parsing fails and no fallback is configured.
        Exception: when the LLM call fails and no fallback is configured.
    """
    cfg = get_settings().agents.summarizer
    model = spec.model or cfg.model
    max_tokens = spec.max_tokens or cfg.max_tokens
    effort = spec.effort or cfg.effort

    with span(tracer, spec.resolved_span_name) as sp:
        if spec.use_circuit_breaker and not _breaker.allow():
            logger.info("%s circuit open, using fallback", spec.name)
            if spec.fallback is not None:
                set_attrs(sp, {
                    f"{spec.name}.source": "fallback",
                    f"{spec.name}.reason": "circuit_open",
                })
                return spec.fallback(inputs)
            raise RuntimeError(f"{spec.name} circuit breaker is open and no fallback configured")

        try:
            client = client or anthropic.AsyncAnthropic(
                api_key=os.environ[SKINSURE_API_KEY_ENV],
            )
            user_message = spec.build_context(inputs)

            response = await asyncio.wait_for(
                client.messages.create(
                    model=model,
                    max_tokens=max_tokens,
                    output_config={"effort": effort},
                    system=spec.system_prompt,
                    messages=[{"role": "user", "content": user_message}],
                ),
                timeout=spec.timeout_s,
            )

            raw = _extract_text(response)
            result = spec.parse_response(raw)

            if spec.post_process is not None:
                result = spec.post_process(result, inputs)

            if spec.use_circuit_breaker:
                _breaker.record_success()

            set_attrs(sp, {
                f"{spec.name}.source": "llm",
                f"{spec.name}.success": True,
            })
            return result

        except Exception as exc:
            logger.warning("%s failed (%s: %s)", spec.name, type(exc).__name__, exc)
            if spec.use_circuit_breaker:
                _breaker.record_failure()

            if spec.fallback is not None:
                set_attrs(sp, {
                    f"{spec.name}.source": "fallback",
                    f"{spec.name}.reason": type(exc).__name__,
                    f"{spec.name}.success": False,
                })
                return spec.fallback(inputs)

            set_attrs(sp, {
                f"{spec.name}.success": False,
                f"{spec.name}.error_type": type(exc).__name__,
            })
            raise


def get_breaker() -> CircuitBreaker:
    """Expose the shared circuit breaker for testing."""
    return _breaker
