"""Integration tests for the Postgres/pgvector backend.

They need a real Postgres with the pgvector extension and are skipped unless
`TEST_DATABASE_URL` is set, e.g.

    docker compose up -d db
    TEST_DATABASE_URL=postgresql://rag:rag@localhost:5432/rag pytest tests/test_pgvector.py

CI provides one as a service container. The target database is dedicated to
tests: the fixture drops and recreates the `rag_*` tables.
"""
from __future__ import annotations

import os

import numpy as np
import pytest

from enterprise_rag.bootstrap import build_system, seed_demo_tenants
from enterprise_rag.types import Chunk, Identity
from tests.fakes import DIM, HashingEncoder

DATABASE_URL = os.getenv("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not DATABASE_URL, reason="TEST_DATABASE_URL not set (needs Postgres + pgvector)")

def _chunk(i: int, tenant: str, text: str, category: str | None = None) -> Chunk:
    return Chunk(
        chunk_id=f"c{i}", doc_id=f"d{i // 3}", tenant_id=tenant, text=text, context_prefix="Handbook",
        position=i, metadata={"category": category or tenant},
    )


@pytest.fixture()
def pool():
    from enterprise_rag.store.pg import create_pool, ensure_schema

    p = create_pool(DATABASE_URL)
    with p.connection() as conn:
        conn.execute("DROP TABLE IF EXISTS rag_chunks, rag_doc_owners, rag_api_keys")
    ensure_schema(p, DIM)
    yield p
    p.close()


@pytest.fixture()
def stores(pool):
    from enterprise_rag.store.pg import PgSparseIndex, PgVectorStore

    return PgVectorStore(pool, dim=DIM), PgSparseIndex(pool)


def _unit(rng, n):
    m = rng.normal(size=(n, DIM)).astype(np.float32)
    return m / np.linalg.norm(m, axis=1, keepdims=True)


# ---------------------------------------------------------------- vector store

def test_upsert_search_delete_roundtrip(stores):
    vs, _ = stores
    rng = np.random.default_rng(0)
    chunks = [_chunk(i, "acme", f"text {i}") for i in range(10)]
    vecs = _unit(rng, 10)
    vs.upsert(chunks, vecs)
    vs.upsert(chunks, vecs)  # idempotent upsert, no duplicates
    assert len(vs) == 10 and vs.count_for_tenant("acme") == 10 and vs.count_for_tenant("nope") == 0

    hits = vs.search(vecs[4], top_k=3, tenant_id="acme")
    assert hits[0][0].chunk_id == "c4" and hits[0][1] == pytest.approx(1.0, abs=1e-5)
    assert hits[0][0].metadata["category"] == "acme" and hits[0][0].context_prefix == "Handbook"

    got = vs.get_vectors(["c4", "missing"])
    assert set(got) == {"c4"} and np.allclose(got["c4"], vecs[4], atol=1e-5)

    assert vs.delete(["c4"]) == 1 and vs.delete([]) == 0
    assert vs.delete_by_doc("d0") == 3
    assert len(vs) == 6


def test_search_never_returns_another_tenants_rows(stores):
    vs, _ = stores
    rng = np.random.default_rng(1)
    chunks = [_chunk(i, "acme" if i < 20 else "globex", f"policy {i}") for i in range(30)]
    vecs = _unit(rng, 30)
    vs.upsert(chunks, vecs)
    # query with a globex vector but ask as acme: globex's exact match must not appear
    hits = vs.search(vecs[25], top_k=50, tenant_id="acme")
    assert hits and {c.tenant_id for c, _ in hits} == {"acme"}
    assert "c25" not in {c.chunk_id for c, _ in hits}


def test_category_filter(stores):
    vs, _ = stores
    rng = np.random.default_rng(2)
    chunks = [_chunk(i, "acme", f"t{i}", category="hr" if i % 2 else "it") for i in range(10)]
    vs.upsert(chunks, _unit(rng, 10))
    hits = vs.search(_unit(rng, 1)[0], top_k=20, tenant_id="acme", categories={"hr"})
    assert hits and {c.metadata["category"] for c, _ in hits} == {"hr"}


def test_exact_fallback_when_ann_returns_too_few(stores, monkeypatch):
    """Filtered HNSW can return fewer than top_k rows even though more match. Simulate
    that lossy ANN result deterministically and check the exact scan fills it in."""
    vs, _ = stores
    rng = np.random.default_rng(3)
    chunks = [_chunk(i, "acme", f"t{i}") for i in range(25)]
    vecs = _unit(rng, 25)
    vs.upsert(chunks, vecs)
    q = _unit(rng, 1)[0]

    monkeypatch.setattr(type(vs), "_run_ann", lambda self, *a, **k: [])
    hits = vs.search(q, top_k=10, tenant_id="acme")

    expected = [f"c{i}" for i in np.argsort(-(vecs @ q))[:10]]
    assert [c.chunk_id for c, _ in hits] == expected
    assert vs.exact_fallbacks == 1


def test_no_fallback_when_tenant_genuinely_has_fewer_rows(stores):
    vs, _ = stores
    rng = np.random.default_rng(4)
    vs.upsert([_chunk(i, "tiny", f"t{i}") for i in range(3)], _unit(rng, 3))
    assert len(vs.search(_unit(rng, 1)[0], top_k=10, tenant_id="tiny")) == 3
    assert vs.exact_fallbacks == 0


def test_dimension_mismatch_fails_loudly(pool, stores):
    from enterprise_rag.store.pg import PgVectorStore

    with pytest.raises(RuntimeError, match="vector\\(128\\).*64"):
        PgVectorStore(pool, dim=64)
    vs, _ = stores
    with pytest.raises(ValueError, match="does not match"):
        vs.upsert([_chunk(0, "acme", "x")], np.ones((1, 64), dtype=np.float32))


# ---------------------------------------------------------------- sparse (FTS)

def test_full_text_search_ranks_and_respects_tenant(stores):
    vs, sp = stores
    rng = np.random.default_rng(5)
    chunks = [
        _chunk(0, "acme", "Employees receive twenty days of paid vacation leave each year"),
        _chunk(1, "acme", "Expense reports must be filed within thirty days"),
        _chunk(2, "globex", "Paid vacation leave at Globex is thirty days"),
    ]
    vs.upsert(chunks, _unit(rng, 3))
    sp.add(chunks)
    hits = sp.search("how much paid vacation leave do I get", top_k=5, tenant_id="acme")
    assert hits[0][0].chunk_id == "c0"
    assert {c.tenant_id for c, _ in hits} == {"acme"}
    assert sp.search("the of and", top_k=5, tenant_id="acme") == []  # stop-words only
    assert sp.search("", top_k=5, tenant_id="acme") == []


def test_full_text_query_cannot_inject_sql_or_tsquery_operators(stores):
    vs, sp = stores
    rng = np.random.default_rng(6)
    chunks = [_chunk(0, "acme", "leave policy")]
    vs.upsert(chunks, _unit(rng, 1))
    for nasty in ["'; DROP TABLE rag_chunks; --", "leave & !policy | (x", "leave:* <-> policy", "\\' OR 1=1"]:
        sp.search(nasty, top_k=5, tenant_id="acme")  # must not raise
    assert len(vs) == 1


def test_vocabulary_per_tenant_and_invalidation(stores):
    vs, sp = stores
    rng = np.random.default_rng(7)
    a = [_chunk(0, "acme", "zebra zebra stripes")]
    vs.upsert(a, _unit(rng, 1))
    assert sp.vocabulary("acme")["zebra"] == 2 and sp.vocabulary("globex") == {}
    b = [_chunk(1, "acme", "giraffe")]
    vs.upsert(b, _unit(rng, 1))
    sp.add(b)  # invalidates the cache
    assert sp.vocabulary("acme")["giraffe"] == 1


# ---------------------------------------------------------------- ownership / keys

def test_ownership_is_tenant_scoped_and_durable(pool):
    from enterprise_rag.store.pg import PgOwnershipStore

    o = PgOwnershipStore(pool)
    o.record("alice", "d1", "acme")
    o.record("alice", "d2", "globex")
    assert o.docs_for("alice") == {"d1", "d2"}
    assert o.docs_for("alice", "acme") == {"d1"}
    assert o.forget_user("alice", "acme") == 1
    assert o.docs_for("alice") == {"d2"}
    assert PgOwnershipStore(pool).docs_for("alice") == {"d2"}  # a "new process" sees the same data


def test_api_keys_are_hashed_revocable_and_persistent(pool):
    from enterprise_rag.store.pg import PgApiKeyAuthenticator

    auth = PgApiKeyAuthenticator(pool)
    token = auth.register("u1", "acme", ("admin",))
    assert auth.authenticate(token) == Identity(user_id="u1", tenant_id="acme", roles=("admin",))
    assert PgApiKeyAuthenticator(pool).authenticate(token) is not None
    with pool.connection() as conn:
        stored = [r[0] for r in conn.execute("SELECT key_hash FROM rag_api_keys")]
    assert token not in stored  # only the hash is stored
    assert auth.authenticate("sk-wrong") is None
    assert auth.revoke(token) is True and auth.authenticate(token) is None


# ---------------------------------------------------------------- full system on pgvector

@pytest.fixture()
def pg_system(pool, tmp_path):
    pool.close()  # build_system creates its own pool; the fixture only needed a clean schema
    from enterprise_rag.store.pg import create_pool

    p = create_pool(DATABASE_URL)
    with p.connection() as conn:
        conn.execute("DROP TABLE IF EXISTS rag_chunks, rag_doc_owners, rag_api_keys")
    p.close()
    systems = []

    def make():
        s = build_system(vector_backend="pgvector", database_url=DATABASE_URL, encoder=HashingEncoder(), index_dir=tmp_path)
        systems.append(s)
        return s

    yield make
    for s in systems:
        try:
            s.close()
        except Exception:  # noqa: BLE001 - already closed by the test
            pass


@pytest.mark.asyncio
async def test_end_to_end_answers_from_postgres(pg_system):
    system = pg_system()
    keys = seed_demo_tenants(system)
    assert system.backend == "pgvector" and system.is_ready()
    identity = system.authenticator.authenticate(keys["acme"])
    response = await system.pipeline.answer("How many days of PTO do employees get?", identity)
    assert "20 days" in response.answer and response.citations and not response.abstained


@pytest.mark.asyncio
async def test_tenant_isolation_end_to_end_in_postgres(pg_system):
    system = pg_system()
    keys = seed_demo_tenants(system)
    acme = system.authenticator.authenticate(keys["acme"])
    globex = system.authenticator.authenticate(keys["globex"])
    for identity in (acme, globex):
        chunks = await system.retriever.retrieve("vacation leave policy", identity)
        assert chunks and {c.chunk.tenant_id for c in chunks} == {identity.tenant_id}


@pytest.mark.asyncio
async def test_out_of_corpus_question_still_abstains_on_postgres(pg_system):
    system = pg_system()
    keys = seed_demo_tenants(system)
    identity = system.authenticator.authenticate(keys["acme"])
    response = await system.pipeline.answer("What is the airspeed velocity of an unladen swallow?", identity)
    assert response.abstained and response.citations == []


def test_restart_keeps_data_keys_and_seeding_is_idempotent(pg_system):
    first = pg_system()
    keys = seed_demo_tenants(first)
    chunks_after_first_seed = len(first.vector_store)
    first.close()

    second = pg_system()  # a "restart": new process-level objects, same database
    assert len(second.vector_store) == chunks_after_first_seed
    seed_demo_tenants(second)  # must not duplicate documents
    assert len(second.vector_store) == chunks_after_first_seed
    assert second.authenticator.authenticate(keys["acme"]) is not None  # old key still valid


def test_gdpr_erasure_survives_a_restart_and_cascades(pg_system):
    first = pg_system()
    seed_demo_tenants(first)
    first.close()

    system = pg_system()  # ownership was in memory before; it must now come from Postgres
    before = system.vector_store.count_for_tenant("acme")
    other = system.vector_store.count_for_tenant("globex")
    report = system.compliance.erase_user("acme-demo-user", "acme")
    assert report.documents_removed == 4 and report.chunks_removed == before
    assert system.vector_store.count_for_tenant("acme") == 0
    assert system.vector_store.count_for_tenant("globex") == other  # other tenants untouched
    assert system.sparse_index.vocabulary("acme") == {}
    assert system.compliance.erase_user("acme-demo-user", "acme").documents_removed == 0  # idempotent


def test_corpus_fitted_encoder_is_rejected_with_pgvector(tmp_path):
    with pytest.raises(RuntimeError, match="pretrained encoder"):
        build_system(vector_backend="pgvector", database_url=DATABASE_URL, encoder_backend="tfidf", index_dir=tmp_path)


# ---------------------------------------------------------------- admin CLI

def test_admin_cli_keys_and_idempotent_ingest(pg_system, tmp_path, capsys):
    from enterprise_rag import admin

    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "leave.md").write_text("# Leave\n\nEmployees get twenty five days of paid vacation leave.\n")
    (docs / "travel.md").write_text("# Travel\n\nBook flights through the corporate travel portal.\n")

    def factory():
        return pg_system()

    assert admin.main(["create-key", "--tenant", "acme", "--user", "ada", "--roles", "admin,member"], factory) == 0
    token = capsys.readouterr().out.strip()
    assert token.startswith("sk-")

    ingest = ["ingest", "--tenant", "acme", "--user", "ada", "--path", str(docs), "--category", "hr"]
    assert admin.main(ingest, factory) == 0
    probe = pg_system()
    first_count = probe.vector_store.count_for_tenant("acme")
    assert first_count >= 2
    identity = probe.authenticator.authenticate(token)
    assert identity.roles == ("admin", "member") and identity.tenant_id == "acme"

    # edit a policy, re-run: replaced in place, not duplicated
    (docs / "leave.md").write_text("# Leave\n\nEmployees get thirty days of paid vacation leave.\n")
    assert admin.main(ingest, factory) == 0
    assert probe.vector_store.count_for_tenant("acme") == first_count
    hits = probe.sparse_index.search("paid vacation leave", top_k=5, tenant_id="acme")
    assert "thirty" in hits[0][0].text and all("twenty five" not in c.text for c, _ in hits)

    # ownership recorded, so the user can be erased later
    assert probe.compliance.ownership.docs_for("ada", "acme")

    assert admin.main(["revoke-key", "--token", token], factory) == 0
    assert probe.authenticator.authenticate(token) is None
    assert admin.main(["revoke-key", "--token", token], factory) == 1  # already revoked
