"""Tests for the AgentSpec / invoke_agent choke-point."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from src.agents.invoke import get_breaker, invoke_agent
from src.agents.spec import AgentSpec


# -- helpers ----------------------------------------------------------------

def _fake_response(text: str) -> SimpleNamespace:
    return SimpleNamespace(
        content=[SimpleNamespace(type="text", text=text)],
        usage=SimpleNamespace(
            input_tokens=10, output_tokens=10,
            cache_read_input_tokens=0, cache_creation_input_tokens=0,
        ),
    )


class FakeClient:
    def __init__(self, text: str = '{"ok": true}'):
        self._text = text
        self.calls: list[dict] = []
        self.messages = SimpleNamespace(create=self._create)

    async def _create(self, **kwargs):
        self.calls.append(kwargs)
        return _fake_response(self._text)


class FailingClient:
    def __init__(self):
        self.messages = SimpleNamespace(create=self._create)

    async def _create(self, **kwargs):
        raise RuntimeError("LLM unavailable")


def _simple_spec(**overrides) -> AgentSpec:
    defaults = dict(
        name="test_agent",
        system_prompt="You are a test agent.",
        build_context=lambda inputs: f"Input: {inputs.get('value', '')}",
        parse_response=json.loads,
    )
    defaults.update(overrides)
    return AgentSpec(**defaults)


def _run(coro):
    return asyncio.run(coro)


# -- AgentSpec unit tests ---------------------------------------------------

class TestAgentSpec:
    def test_resolved_span_name_default(self):
        spec = _simple_spec()
        assert spec.resolved_span_name == "agent.test_agent"

    def test_resolved_span_name_override(self):
        spec = _simple_spec(span_name="custom.span")
        assert spec.resolved_span_name == "custom.span"

    def test_frozen(self):
        spec = _simple_spec()
        with pytest.raises(AttributeError):
            spec.name = "changed"


# -- invoke_agent tests -----------------------------------------------------

class TestInvokeAgent:
    @pytest.fixture(autouse=True)
    def _reset_breaker(self):
        get_breaker().reset()
        yield
        get_breaker().reset()

    def test_happy_path(self):
        client = FakeClient('{"status": "ok"}')
        spec = _simple_spec()
        result = _run(invoke_agent(spec, {"value": "hello"}, client=client))
        assert result == {"status": "ok"}
        assert len(client.calls) == 1
        assert client.calls[0]["system"] == "You are a test agent."

    def test_build_context_receives_inputs(self):
        client = FakeClient('{}')
        seen = {}

        def capture(inputs):
            seen.update(inputs)
            return "msg"

        spec = _simple_spec(build_context=capture)
        _run(invoke_agent(spec, {"foo": "bar"}, client=client))
        assert seen == {"foo": "bar"}

    def test_post_process_called(self):
        client = FakeClient('{"x": 1}')

        def add_flag(parsed, inputs):
            parsed["processed"] = True
            return parsed

        spec = _simple_spec(post_process=add_flag)
        result = _run(invoke_agent(spec, {}, client=client))
        assert result["processed"] is True

    def test_fallback_on_failure(self):
        spec = _simple_spec(
            fallback=lambda inputs: {"fallback": True, "v": inputs.get("v")},
        )
        result = _run(invoke_agent(spec, {"v": 42}, client=FailingClient()))
        assert result == {"fallback": True, "v": 42}

    def test_raises_without_fallback(self):
        spec = _simple_spec()
        with pytest.raises(RuntimeError, match="LLM unavailable"):
            _run(invoke_agent(spec, {}, client=FailingClient()))

    def test_parse_failure_uses_fallback(self):
        client = FakeClient("not valid json at all")
        spec = _simple_spec(
            fallback=lambda inputs: {"fallback": True},
        )
        result = _run(invoke_agent(spec, {}, client=client))
        assert result["fallback"] is True

    def test_circuit_breaker_opens_after_failures(self):
        breaker = get_breaker()
        spec = _simple_spec(
            use_circuit_breaker=True,
            fallback=lambda inputs: {"source": "fallback"},
        )
        for _ in range(3):
            _run(invoke_agent(spec, {}, client=FailingClient()))

        assert breaker.is_open

        result = _run(invoke_agent(spec, {}, client=FakeClient('{"ok": true}')))
        assert result == {"source": "fallback"}

    def test_circuit_breaker_no_fallback_raises(self):
        spec = _simple_spec(use_circuit_breaker=True)
        for _ in range(3):
            with pytest.raises(RuntimeError):
                _run(invoke_agent(spec, {}, client=FailingClient()))

        with pytest.raises(RuntimeError, match="circuit breaker is open"):
            _run(invoke_agent(spec, {}, client=FailingClient()))

    def test_config_overrides(self):
        client = FakeClient('{}')
        spec = _simple_spec(model="custom-model", max_tokens=500, effort="high")
        _run(invoke_agent(spec, {}, client=client))
        call = client.calls[0]
        assert call["model"] == "custom-model"
        assert call["max_tokens"] == 500
        assert call["output_config"] == {"effort": "high"}

    def test_timeout(self):
        class SlowClient:
            def __init__(self):
                self.messages = SimpleNamespace(create=self._create)
            async def _create(self, **kwargs):
                await asyncio.sleep(5)
                return _fake_response('{}')

        spec = _simple_spec(timeout_s=0.01, fallback=lambda i: {"timed_out": True})
        result = _run(invoke_agent(spec, {}, client=SlowClient()))
        assert result["timed_out"] is True
