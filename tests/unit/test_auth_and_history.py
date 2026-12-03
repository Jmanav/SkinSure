"""Tests for Phase 5: auth, rate limits, and history."""
from __future__ import annotations

import asyncio
import base64
import time

import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import Depends, FastAPI, Request
from fastapi.testclient import TestClient

from api.middleware.auth import CognitoAuth, get_current_user
from api.middleware.rate_limiter import InMemoryRateLimiter
from api.data.history import HistoryRecord, InMemoryHistoryStore


# ---------------------------------------------------------------------------
# Fixtures — RSA keys and JWT helpers
# ---------------------------------------------------------------------------

KID = "test-kid-001"
REGION = "us-east-1"
POOL_ID = "us-east-1_TestPool"
CLIENT_ID = "test-client-id"
ISS = f"https://cognito-idp.{REGION}.amazonaws.com/{POOL_ID}"


@pytest.fixture()
def rsa_keypair():
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    return private_key, private_key.public_key()


@pytest.fixture()
def jwks_dict(rsa_keypair):
    _, public_key = rsa_keypair
    nums = public_key.public_numbers()

    def _int_to_base64url(n: int, length: int) -> str:
        return base64.urlsafe_b64encode(n.to_bytes(length, "big")).rstrip(b"=").decode()

    return {
        KID: {
            "kty": "RSA",
            "kid": KID,
            "use": "sig",
            "alg": "RS256",
            "n": _int_to_base64url(nums.n, 256),
            "e": _int_to_base64url(nums.e, 3),
        }
    }


@pytest.fixture()
def make_token(rsa_keypair):
    private_key, _ = rsa_keypair
    pem = private_key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )

    def _make(
        sub: str = "user-123",
        iss: str = ISS,
        token_use: str = "access",
        client_id: str = CLIENT_ID,
        exp: float | None = None,
        kid: str = KID,
    ) -> str:
        now = time.time()
        payload = {
            "sub": sub,
            "iss": iss,
            "token_use": token_use,
            "client_id": client_id,
            "iat": now,
            "exp": exp if exp is not None else now + 3600,
        }
        return jwt.encode(payload, pem, algorithm="RS256", headers={"kid": kid})

    return _make


@pytest.fixture()
def cognito_auth(jwks_dict):
    auth = CognitoAuth(region=REGION, user_pool_id=POOL_ID, client_id=CLIENT_ID)
    auth._jwks = jwks_dict
    return auth


@pytest.fixture()
def test_app(cognito_auth):
    app = FastAPI()
    app.state.auth = cognito_auth

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/protected")
    async def protected(user_id: str = Depends(get_current_user)):
        return {"user_id": user_id}

    return app


@pytest.fixture()
def client(test_app):
    return TestClient(test_app)


# ---------------------------------------------------------------------------
# Auth tests
# ---------------------------------------------------------------------------


class TestAuth:
    def test_valid_token(self, client, make_token):
        token = make_token(sub="user-abc")
        resp = client.get("/protected", headers={"Authorization": f"Bearer {token}"})
        assert resp.status_code == 200
        assert resp.json()["user_id"] == "user-abc"

    def test_missing_token(self, client):
        resp = client.get("/protected")
        assert resp.status_code == 401

    def test_expired_token(self, client, make_token):
        token = make_token(exp=time.time() - 60)
        resp = client.get("/protected", headers={"Authorization": f"Bearer {token}"})
        assert resp.status_code == 401

    def test_wrong_client_id(self, client, make_token):
        token = make_token(client_id="wrong-client")
        resp = client.get("/protected", headers={"Authorization": f"Bearer {token}"})
        assert resp.status_code == 401

    def test_wrong_token_use(self, client, make_token):
        token = make_token(token_use="id")
        resp = client.get("/protected", headers={"Authorization": f"Bearer {token}"})
        assert resp.status_code == 401

    def test_health_no_auth(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"


# ---------------------------------------------------------------------------
# Rate limit tests (async methods, in-memory backend)
# ---------------------------------------------------------------------------


def _run(coro):
    return asyncio.run(coro)


class TestRateLimiter:
    def test_user_under_limit(self):
        limiter = InMemoryRateLimiter()
        for _ in range(5):
            assert _run(limiter.check_user_limit("user-1"))
            _run(limiter.increment_user("user-1"))

    def test_user_over_limit(self):
        limiter = InMemoryRateLimiter()
        for _ in range(5):
            _run(limiter.increment_user("user-1"))
        assert not _run(limiter.check_user_limit("user-1"))

    def test_global_claude_limit(self):
        limiter = InMemoryRateLimiter()
        for _ in range(200):
            _run(limiter.increment_claude())
        assert not _run(limiter.check_global_claude_limit())

    def test_counters_reset_on_new_date(self):
        limiter = InMemoryRateLimiter()
        for _ in range(5):
            _run(limiter.increment_user("user-1"))
        assert not _run(limiter.check_user_limit("user-1"))
        limiter._current_date = "1970-01-01"
        assert _run(limiter.check_user_limit("user-1"))


# ---------------------------------------------------------------------------
# History tests (async methods, in-memory backend)
# ---------------------------------------------------------------------------


def _make_record(user_id: str = "user-1", record_id: str = "req-1", **kwargs) -> HistoryRecord:
    defaults = dict(
        record_id=record_id,
        user_id=user_id,
        created_at="2026-12-03T10:00:00+00:00",
        condition="melanoma",
        severity="urgent",
        confidence=0.95,
        degraded=False,
    )
    defaults.update(kwargs)
    return HistoryRecord(**defaults)


class TestHistory:
    def test_save_and_list(self):
        store = InMemoryHistoryStore()
        for i in range(3):
            _run(store.save(_make_record(record_id=f"req-{i}", created_at=f"2026-12-03T1{i}:00:00+00:00")))
        records = _run(store.list_records("user-1"))
        assert len(records) == 3
        assert records[0].record_id == "req-2"

    def test_list_empty(self):
        store = InMemoryHistoryStore()
        assert _run(store.list_records("unknown-user")) == []

    def test_delete_user_data(self):
        store = InMemoryHistoryStore()
        _run(store.save(_make_record(record_id="req-1")))
        _run(store.save(_make_record(record_id="req-2")))
        count = _run(store.delete_user_data("user-1"))
        assert count == 2
        assert _run(store.list_records("user-1")) == []

    def test_user_isolation(self):
        store = InMemoryHistoryStore()
        _run(store.save(_make_record(user_id="user-a", record_id="req-a")))
        _run(store.save(_make_record(user_id="user-b", record_id="req-b")))
        a_records = _run(store.list_records("user-a"))
        b_records = _run(store.list_records("user-b"))
        assert len(a_records) == 1
        assert a_records[0].record_id == "req-a"
        assert len(b_records) == 1
        assert b_records[0].record_id == "req-b"
