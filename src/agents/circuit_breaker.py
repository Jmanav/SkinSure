"""Simple circuit breaker for the LLM summarizer.

After ``failure_threshold`` failures within ``window_s`` seconds, the circuit opens
and stays open for ``cooldown_s`` seconds. While open, ``allow()`` returns False and
the caller should use the template fallback instead of calling the LLM.
"""
from __future__ import annotations

import time
from collections import deque
from threading import Lock


class CircuitBreaker:
    def __init__(
        self,
        failure_threshold: int = 3,
        window_s: float = 60.0,
        cooldown_s: float = 120.0,
    ) -> None:
        self._threshold = failure_threshold
        self._window = window_s
        self._cooldown = cooldown_s
        self._failures: deque[float] = deque()
        self._open_until: float = 0.0
        self._lock = Lock()

    @property
    def is_open(self) -> bool:
        return time.monotonic() < self._open_until

    def allow(self) -> bool:
        """Return True if the circuit is closed (calls are allowed)."""
        return not self.is_open

    def record_failure(self) -> None:
        """Record a failure and open the circuit if the threshold is reached."""
        now = time.monotonic()
        with self._lock:
            self._failures.append(now)
            cutoff = now - self._window
            while self._failures and self._failures[0] < cutoff:
                self._failures.popleft()
            if len(self._failures) >= self._threshold:
                self._open_until = now + self._cooldown
                self._failures.clear()

    def record_success(self) -> None:
        """Record a success. Resets the failure window (but does not close an open circuit early)."""
        with self._lock:
            self._failures.clear()

    def reset(self) -> None:
        """Force-close the circuit (for testing)."""
        with self._lock:
            self._failures.clear()
            self._open_until = 0.0
