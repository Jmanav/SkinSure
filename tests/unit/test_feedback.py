"""Tests for Phase 6: feedback endpoint and JSON logging."""
from __future__ import annotations

import json
import logging

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from api.logging_config import JSONFormatter


# ---------------------------------------------------------------------------
# Feedback endpoint tests
# ---------------------------------------------------------------------------

@pytest.fixture()
def client():
    app = create_app(ensemble=object(), explainer=None, client=None)
    with TestClient(app) as c:
        yield c


class TestFeedback:
    def test_submit_feedback_up(self, client):
        resp = client.post("/feedback", json={
            "request_id": "test-req-123",
            "rating": "up",
            "comment": "Great result",
        })
        assert resp.status_code == 200
        data = resp.json()
        assert data["stored"] is True
        assert data["request_id"] == "test-req-123"

    def test_submit_feedback_down(self, client):
        resp = client.post("/feedback", json={
            "request_id": "test-req-456",
            "rating": "down",
        })
        assert resp.status_code == 200

    def test_invalid_rating(self, client):
        resp = client.post("/feedback", json={
            "request_id": "test-req-789",
            "rating": "sideways",
        })
        assert resp.status_code == 422

    def test_missing_request_id(self, client):
        resp = client.post("/feedback", json={
            "rating": "up",
        })
        assert resp.status_code == 422


# ---------------------------------------------------------------------------
# JSON logging tests
# ---------------------------------------------------------------------------

class TestJSONFormatter:
    def test_format_produces_valid_json(self):
        formatter = JSONFormatter()
        record = logging.LogRecord(
            name="test", level=logging.INFO, pathname="", lineno=0,
            msg="hello world", args=(), exc_info=None,
        )
        line = formatter.format(record)
        parsed = json.loads(line)
        assert parsed["message"] == "hello world"
        assert parsed["level"] == "INFO"
        assert "timestamp" in parsed

    def test_format_includes_request_id(self):
        formatter = JSONFormatter()
        record = logging.LogRecord(
            name="test", level=logging.INFO, pathname="", lineno=0,
            msg="with id", args=(), exc_info=None,
        )
        record.request_id = "abc-123"
        line = formatter.format(record)
        parsed = json.loads(line)
        assert parsed["request_id"] == "abc-123"

    def test_format_includes_exception(self):
        formatter = JSONFormatter()
        try:
            raise ValueError("boom")
        except ValueError:
            import sys
            record = logging.LogRecord(
                name="test", level=logging.ERROR, pathname="", lineno=0,
                msg="error", args=(), exc_info=sys.exc_info(),
            )
        line = formatter.format(record)
        parsed = json.loads(line)
        assert "exception" in parsed
        assert "ValueError" in parsed["exception"]
