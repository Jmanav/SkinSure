from __future__ import annotations

import logging
from typing import Any

import httpx
import jwt
from fastapi import HTTPException, Request

logger = logging.getLogger(__name__)


class CognitoAuth:
    """Validate Cognito access tokens against the user pool's JWKS."""

    def __init__(
        self,
        region: str,
        user_pool_id: str,
        client_id: str,
        *,
        jwks_url: str | None = None,
    ) -> None:
        self.region = region
        self.user_pool_id = user_pool_id
        self.client_id = client_id
        self.issuer = f"https://cognito-idp.{region}.amazonaws.com/{user_pool_id}"
        self._jwks_url = jwks_url or f"{self.issuer}/.well-known/jwks.json"
        self._jwks: dict[str, dict[str, Any]] | None = None

    async def _fetch_jwks(self) -> dict[str, dict[str, Any]]:
        if self._jwks is not None:
            return self._jwks
        async with httpx.AsyncClient() as client:
            resp = await client.get(self._jwks_url, timeout=10)
            resp.raise_for_status()
            keys = resp.json()["keys"]
        self._jwks = {k["kid"]: k for k in keys}
        return self._jwks

    async def verify_token(self, token: str) -> dict[str, Any]:
        try:
            unverified_header = jwt.get_unverified_header(token)
        except jwt.exceptions.DecodeError:
            raise HTTPException(401, "Invalid token format")

        kid = unverified_header.get("kid")
        if not kid:
            raise HTTPException(401, "Token missing key id")

        jwks = await self._fetch_jwks()
        jwk = jwks.get(kid)
        if jwk is None:
            self._jwks = None
            jwks = await self._fetch_jwks()
            jwk = jwks.get(kid)
            if jwk is None:
                raise HTTPException(401, "Unknown signing key")

        public_key = jwt.algorithms.RSAAlgorithm.from_jwk(jwk)

        try:
            claims = jwt.decode(
                token,
                public_key,
                algorithms=["RS256"],
                issuer=self.issuer,
                options={"require": ["exp", "iss", "token_use", "client_id", "sub"]},
            )
        except jwt.ExpiredSignatureError:
            raise HTTPException(401, "Token has expired")
        except jwt.InvalidIssuerError:
            raise HTTPException(401, "Invalid token issuer")
        except jwt.InvalidTokenError:
            raise HTTPException(401, "Invalid token")

        if claims.get("token_use") != "access":
            raise HTTPException(401, "Token is not an access token")
        if claims.get("client_id") != self.client_id:
            raise HTTPException(401, "Token was not issued for this application")

        return claims


async def get_current_user(request: Request) -> str:
    """FastAPI dependency that extracts and validates the bearer token.

    Returns the user_id (Cognito ``sub`` claim).  When auth is not configured
    (no COGNITO_USER_POOL_ID), returns ``"anonymous"`` so the app still works
    in dev/test without Cognito.
    """
    auth: CognitoAuth | None = getattr(request.app.state, "auth", None)
    if auth is None:
        return "anonymous"

    header = request.headers.get("authorization", "")
    if not header.lower().startswith("bearer "):
        raise HTTPException(401, "Missing or invalid authorization")

    token = header[7:]
    claims = await auth.verify_token(token)
    return claims["sub"]
