"""Declarative specification for a single LLM agent call.

Every agent in SkinSure — clinical summarizer, treatment advisor, and future
agents (doctor referral, pharmacy locator) — is described by an ``AgentSpec``
rather than each building its own client, timeout and prompt. ``invoke_agent``
(in ``invoke.py``) is the single execution choke-point.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass(frozen=True)
class AgentSpec:
    """Declarative description of one LLM agent call.

    Attributes:
        name: human-readable slug used in logs and span names (e.g. "summarizer").
        system_prompt: the system prompt sent to the LLM.
        build_context: a callable ``(inputs) -> str`` that formats the user message.
            Takes a single dict of keyword arguments (agent-specific) and returns the
            user-message string. Pure formatting — no interpretation.
        parse_response: a callable ``(raw_text) -> T`` that parses the LLM's raw text
            response into the agent's result type. Raises ``ValueError`` on failure.
        post_process: optional callable ``(parsed, inputs) -> T`` for deterministic
            post-processing after parsing. ``inputs`` is the same dict passed to
            ``build_context``. Returns the (possibly mutated) result.
        fallback: optional callable ``(inputs) -> T`` that builds a result without the
            LLM (e.g. template summary). When set and the LLM call fails,
            ``invoke_agent`` uses it instead of raising.
        model: LLM model id override. When ``None``, ``invoke_agent`` reads from config.
        max_tokens: override. When ``None``, reads from config.
        effort: override. When ``None``, reads from config.
        timeout_s: how long to wait for the LLM response (seconds).
        span_name: OpenTelemetry span name. Defaults to ``"agent.{name}"``.
        use_circuit_breaker: whether to gate on the shared circuit breaker.
    """
    name: str
    system_prompt: str
    build_context: Callable[[dict[str, Any]], str]
    parse_response: Callable[[str], Any]
    post_process: Callable[[Any, dict[str, Any]], Any] | None = None
    fallback: Callable[[dict[str, Any]], Any] | None = None
    model: str | None = None
    max_tokens: int | None = None
    effort: str | None = None
    timeout_s: float = 30.0
    span_name: str | None = None
    use_circuit_breaker: bool = False

    @property
    def resolved_span_name(self) -> str:
        return self.span_name or f"agent.{self.name}"
