"""Tests specifically for cross-tenant access control — the property the
whole "identity becomes the metadata filter" design in the article rests
on. These run against the fully wired system (see conftest.py) rather
than a single component, because isolation is a property of the whole
pipeline, not any one store.
"""
from __future__ import annotations

import pytest

from enterprise_rag.bootstrap import System


@pytest.mark.asyncio
async def test_retrieval_never_crosses_tenants(seeded_system: tuple[System, dict[str, str]]):
    system, api_keys = seeded_system
    acme_identity = system.authenticator.authenticate(api_keys["acme"])
    globex_identity = system.authenticator.authenticate(api_keys["globex"])

    chunks = await system.retriever.retrieve("PTO policy", acme_identity)
    assert all(sc.chunk.tenant_id == "acme" for sc in chunks)

    chunks = await system.retriever.retrieve("PTO policy", globex_identity)
    assert all(sc.chunk.tenant_id == "globex" for sc in chunks)


@pytest.mark.asyncio
async def test_identical_query_gets_tenant_specific_answers(seeded_system: tuple[System, dict[str, str]]):
    system, api_keys = seeded_system
    acme_identity = system.authenticator.authenticate(api_keys["acme"])
    globex_identity = system.authenticator.authenticate(api_keys["globex"])

    acme_resp = await system.pipeline.answer("How many days of PTO do employees get?", acme_identity)
    globex_resp = await system.pipeline.answer("How many days of PTO do employees get?", globex_identity)

    assert acme_resp.answer != globex_resp.answer
    assert "20 days" in acme_resp.answer
    assert "15 days" in globex_resp.answer or "22 days" in globex_resp.answer
    assert all(c["source_path"] and "acme" in c["source_path"] for c in acme_resp.citations)
    assert all(c["source_path"] and "globex" in c["source_path"] for c in globex_resp.citations)


def test_invalid_api_key_does_not_authenticate(seeded_system: tuple[System, dict[str, str]]):
    system, _ = seeded_system
    assert system.authenticator.authenticate("sk-not-a-real-key") is None
