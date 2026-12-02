"""Tests for the LLM circuit breaker."""
import time

from src.agents.circuit_breaker import CircuitBreaker


class TestCircuitBreaker:
    def test_starts_closed(self):
        cb = CircuitBreaker()
        assert cb.allow()
        assert not cb.is_open

    def test_opens_after_threshold(self):
        cb = CircuitBreaker(failure_threshold=3, window_s=60, cooldown_s=120)
        cb.record_failure()
        cb.record_failure()
        assert cb.allow()
        cb.record_failure()
        assert not cb.allow()

    def test_success_resets_failure_count(self):
        cb = CircuitBreaker(failure_threshold=3, window_s=60, cooldown_s=120)
        cb.record_failure()
        cb.record_failure()
        cb.record_success()
        cb.record_failure()
        assert cb.allow()

    def test_cooldown_closes_circuit(self):
        cb = CircuitBreaker(failure_threshold=1, window_s=60, cooldown_s=0.1)
        cb.record_failure()
        assert not cb.allow()
        time.sleep(0.15)
        assert cb.allow()

    def test_reset_closes_immediately(self):
        cb = CircuitBreaker(failure_threshold=1, window_s=60, cooldown_s=999)
        cb.record_failure()
        assert not cb.allow()
        cb.reset()
        assert cb.allow()

    def test_old_failures_expire(self):
        cb = CircuitBreaker(failure_threshold=3, window_s=0.1, cooldown_s=120)
        cb.record_failure()
        cb.record_failure()
        time.sleep(0.15)
        cb.record_failure()
        assert cb.allow()
