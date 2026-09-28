"""Authentication.

Per the article: "Authenticate before retrieval for access control,
compliance, and auditing. Identity becomes the metadata filter scoping
retrieval per tenant." This is a minimal API-key store (fine for a demo
and for tests); the interface is what matters — `authenticate(token) ->
Identity | None` — so it's a one-file swap to OAuth/OIDC/JWT validation
against a real identity provider in production.
"""
from __future__ import annotations

import hashlib
import secrets

from .types import Identity


class ApiKeyAuthenticator:
    def __init__(self) -> None:
        self._keys: dict[str, Identity] = {}

    def register(self, user_id: str, tenant_id: str, roles: tuple[str, ...] = ()) -> str:
        token = f"sk-{secrets.token_hex(16)}"
        self._keys[self._hash(token)] = Identity(user_id=user_id, tenant_id=tenant_id, roles=roles)
        return token

    def authenticate(self, token: str) -> Identity | None:
        return self._keys.get(self._hash(token))

    @staticmethod
    def _hash(token: str) -> str:
        return hashlib.sha256(token.encode("utf-8")).hexdigest()
