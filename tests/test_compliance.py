from __future__ import annotations

import pytest

from enterprise_rag.bootstrap import System


@pytest.mark.asyncio
async def test_gdpr_erasure_cascades_across_stores(seeded_system: tuple[System, dict[str, str]]):
    system, api_keys = seeded_system
    identity = system.authenticator.authenticate(api_keys["acme"])

    # generate a conversation turn so history has something to erase too
    await system.pipeline.answer("How many days of PTO do employees get?", identity)

    before_vector_count = len(system.vector_store)
    report = system.compliance.erase_user("acme-demo-user")

    assert report.documents_removed == 4  # 4 seeded acme docs
    assert report.chunks_removed > 0
    assert report.history_rows_removed >= 1
    assert len(system.vector_store) < before_vector_count

    # object store should no longer have any acme documents
    remaining_acme_docs = [
        d for doc_id in system.object_store.all_ids()
        if (d := system.object_store.get(doc_id)) is not None and d.tenant_id == "acme"
    ]
    assert remaining_acme_docs == []


def test_gdpr_erasure_of_unknown_user_is_a_safe_noop(seeded_system: tuple[System, dict[str, str]]):
    system, _ = seeded_system
    report = system.compliance.erase_user("nobody-was-ever-here")
    assert report.documents_removed == 0
    assert report.chunks_removed == 0


def test_gdpr_export_returns_owned_documents(seeded_system: tuple[System, dict[str, str]]):
    system, _ = seeded_system
    export = system.compliance.export_user("acme-demo-user")
    assert len(export["documents"]) == 4
    assert all(d["tenant_id"] == "acme" for d in export["documents"])
