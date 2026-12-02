"""Postgres + pgvector backends.

Everything durable lives in one Postgres database, so a single
`docker compose up` gives you a real, restart-safe deployment:

  rag_chunks      chunk text + metadata + embedding (pgvector HNSW) + a
                  generated tsvector column (full-text / sparse side of
                  hybrid search). One row, two indexes, one transaction.
  rag_doc_owners  user -> document ownership, so GDPR erasure still works
                  after a restart (the in-memory map would be lost).
  rag_api_keys    hashed API keys + tenant + roles.

Design notes worth being able to explain in an interview:

* **Tenant isolation is a WHERE clause.** `tenant_id` is pushed into SQL so
  another tenant's rows are never scored, not filtered afterwards.
* **Filtered ANN is lossy, so there is a fallback.** HNSW returns its
  `ef_search` nearest candidates and *then* the WHERE clause removes rows;
  for a selective filter that can return fewer than `top_k` even though
  more matches exist. pgvector >= 0.8 has iterative index scans, which we
  enable when available. On every version, if a search comes back short
  while the tenant verifiably has more rows, we re-run it as an exact
  (index-free) scan so a small tenant is never starved of results.
* **Sparse search is Postgres full-text search**, ranked with `ts_rank_cd`.
  It is not BM25 (the in-memory backend uses BM25), but it covers the same
  role - exact-term matching that embeddings blur - and it is incremental,
  persistent and tenant-filtered in the same query plan. Hybrid fusion
  min-max normalises scores, so the two score scales don't matter.
"""
from __future__ import annotations

import hashlib
import logging
import re
import secrets
import time
from collections import Counter
from typing import Iterable

import numpy as np

from ..retrieval.sparse_index import tokenize
from ..types import Chunk, Identity
from .base import BaseSparseIndex, BaseVectorStore, MetadataFilter

logger = logging.getLogger("enterprise_rag.store.pg")



def _import_psycopg():
    try:
        import psycopg  # noqa: F401
        from psycopg_pool import ConnectionPool  # noqa: F401
        from pgvector.psycopg import register_vector  # noqa: F401
    except ImportError as exc:  # pragma: no cover - exercised only when deps are missing
        raise ImportError(
            "The pgvector backend needs: pip install 'psycopg[binary,pool]' pgvector"
        ) from exc


def create_pool(database_url: str, min_size: int = 1, max_size: int = 10):
    """Create a connection pool with the pgvector type registered on every
    connection. The extension is created first on a throwaway connection
    because `register_vector` needs the `vector` type to already exist."""
    _import_psycopg()
    import psycopg
    from pgvector.psycopg import register_vector
    from psycopg_pool import ConnectionPool

    with psycopg.connect(database_url, autocommit=True) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")

    pool = ConnectionPool(
        conninfo=database_url,
        min_size=min_size,
        max_size=max_size,
        configure=register_vector,
        open=False,
    )
    pool.open(wait=True, timeout=30)
    return pool


def ping(pool) -> bool:
    """Cheap readiness check used by `/ready`."""
    try:
        with pool.connection(timeout=3) as conn:
            conn.execute("SELECT 1")
        return True
    except Exception:  # noqa: BLE001 - any failure means "not ready"
        logger.exception("postgres_ping_failed")
        return False


def _to_numpy(vec) -> np.ndarray:
    """pgvector hands back its own `Vector` type (or a list, depending on how the
    connection was configured); normalise to float32 numpy."""
    if hasattr(vec, "to_numpy"):
        return vec.to_numpy().astype(np.float32, copy=False)
    return np.asarray(vec, dtype=np.float32)


def _parse_version(raw: str) -> tuple[int, ...]:
    return tuple(int(p) for p in re.findall(r"\d+", raw)[:3])


def ensure_schema(pool, dim: int, *, hnsw_m: int = 16, hnsw_ef_construction: int = 64) -> None:
    """Create tables and indexes if missing; refuse to run against a table
    built for a different embedding dimension (that would silently corrupt
    search quality or fail at insert time, so fail loudly at startup)."""
    with pool.connection() as conn:
        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS rag_chunks (
                chunk_id       TEXT PRIMARY KEY,
                doc_id         TEXT NOT NULL,
                tenant_id      TEXT NOT NULL,
                category       TEXT,
                position       INTEGER NOT NULL DEFAULT 0,
                text           TEXT NOT NULL,
                context_prefix TEXT NOT NULL DEFAULT '',
                parent_window  TEXT,
                metadata       JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                embedding      vector({int(dim)}) NOT NULL,
                tsv            tsvector GENERATED ALWAYS AS (
                    to_tsvector('english', coalesce(context_prefix, '') || ' ' || text)
                ) STORED,
                created_at     TIMESTAMPTZ NOT NULL DEFAULT now()
            )
            """
        )
        row = conn.execute(
            """
            SELECT a.atttypmod FROM pg_attribute a
            WHERE a.attrelid = 'rag_chunks'::regclass AND a.attname = 'embedding'
            """
        ).fetchone()
        existing_dim = row[0] if row else None
        if existing_dim not in (None, int(dim)):
            raise RuntimeError(
                f"rag_chunks.embedding is vector({existing_dim}) but the configured encoder "
                f"produces {dim}-dim vectors. Use the matching encoder, or migrate/re-embed the "
                f"table (changing encoders always means re-indexing)."
            )
        conn.execute("CREATE INDEX IF NOT EXISTS rag_chunks_tenant_idx ON rag_chunks (tenant_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS rag_chunks_doc_idx ON rag_chunks (doc_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS rag_chunks_tsv_idx ON rag_chunks USING gin (tsv)")
        conn.execute(
            f"""
            CREATE INDEX IF NOT EXISTS rag_chunks_embedding_hnsw_idx
            ON rag_chunks USING hnsw (embedding vector_cosine_ops)
            WITH (m = {int(hnsw_m)}, ef_construction = {int(hnsw_ef_construction)})
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS rag_doc_owners (
                tenant_id TEXT NOT NULL DEFAULT '',
                user_id   TEXT NOT NULL,
                doc_id    TEXT NOT NULL,
                PRIMARY KEY (tenant_id, user_id, doc_id)
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS rag_api_keys (
                key_hash   TEXT PRIMARY KEY,
                user_id    TEXT NOT NULL,
                tenant_id  TEXT NOT NULL,
                roles      TEXT[] NOT NULL DEFAULT '{}',
                revoked    BOOLEAN NOT NULL DEFAULT FALSE,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now()
            )
            """
        )


def _row_to_chunk(row: dict) -> Chunk:
    return Chunk(
        chunk_id=row["chunk_id"],
        doc_id=row["doc_id"],
        tenant_id=row["tenant_id"],
        text=row["text"],
        context_prefix=row["context_prefix"] or "",
        position=row["position"],
        parent_window=row["parent_window"],
        metadata=row["metadata"] or {},
    )


_CHUNK_COLUMNS = "chunk_id, doc_id, tenant_id, text, context_prefix, position, parent_window, metadata"


def _filter_sql(tenant_id: str | None, categories: Iterable[str] | None) -> tuple[str, list]:
    clauses: list[str] = []
    params: list = []
    if tenant_id is not None:
        clauses.append("tenant_id = %s")
        params.append(tenant_id)
    if categories:
        clauses.append("category = ANY(%s)")
        params.append(list(categories))
    return (" AND ".join(clauses) if clauses else "TRUE"), params


class PgVectorStore(BaseVectorStore):
    def __init__(self, pool, dim: int, *, hnsw_ef_search: int = 100, hnsw_m: int = 16,
                 hnsw_ef_construction: int = 64, auto_schema: bool = True):
        self._pool = pool
        self.dim = dim
        self.ef_search = max(1, min(int(hnsw_ef_search), 1000))  # pgvector caps ef_search at 1000
        if auto_schema:
            ensure_schema(pool, dim, hnsw_m=hnsw_m, hnsw_ef_construction=hnsw_ef_construction)
        with pool.connection() as conn:
            version = conn.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'").fetchone()[0]
        self.pgvector_version = version
        self._iterative_scan = _parse_version(version) >= (0, 8, 0)
        self.exact_fallbacks = 0  # how many searches needed the exact-scan fallback (observable in tests/metrics)

    # --- writes -----------------------------------------------------------
    def upsert(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) != vectors.shape[0]:
            raise ValueError("chunks and vectors must have the same length")
        if vectors.shape[1] != self.dim:
            raise ValueError(f"vector dim {vectors.shape[1]} does not match store dim {self.dim}")
        from psycopg.types.json import Jsonb

        rows = [
            (
                c.chunk_id, c.doc_id, c.tenant_id, c.metadata.get("category"), c.position,
                c.text, c.context_prefix, c.parent_window, Jsonb(c.metadata),
                np.asarray(v, dtype=np.float32),
            )
            for c, v in zip(chunks, vectors)
        ]
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO rag_chunks
                    (chunk_id, doc_id, tenant_id, category, position, text, context_prefix,
                     parent_window, metadata, embedding)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (chunk_id) DO UPDATE SET
                    doc_id = EXCLUDED.doc_id, tenant_id = EXCLUDED.tenant_id,
                    category = EXCLUDED.category, position = EXCLUDED.position,
                    text = EXCLUDED.text, context_prefix = EXCLUDED.context_prefix,
                    parent_window = EXCLUDED.parent_window, metadata = EXCLUDED.metadata,
                    embedding = EXCLUDED.embedding
                """,
                rows,
            )

    def delete(self, chunk_ids: list[str]) -> int:
        if not chunk_ids:
            return 0
        with self._pool.connection() as conn:
            return conn.execute("DELETE FROM rag_chunks WHERE chunk_id = ANY(%s)", (chunk_ids,)).rowcount

    def delete_by_doc(self, doc_id: str) -> int:
        with self._pool.connection() as conn:
            return conn.execute("DELETE FROM rag_chunks WHERE doc_id = %s", (doc_id,)).rowcount

    # --- reads ------------------------------------------------------------
    def __len__(self) -> int:
        with self._pool.connection() as conn:
            return conn.execute("SELECT count(*) FROM rag_chunks").fetchone()[0]

    def count_for_tenant(self, tenant_id: str) -> int:
        with self._pool.connection() as conn:
            return conn.execute("SELECT count(*) FROM rag_chunks WHERE tenant_id = %s", (tenant_id,)).fetchone()[0]

    def get_vectors(self, chunk_ids: list[str]) -> dict[str, np.ndarray]:
        if not chunk_ids:
            return {}
        with self._pool.connection() as conn:
            rows = conn.execute(
                "SELECT chunk_id, embedding FROM rag_chunks WHERE chunk_id = ANY(%s)", (chunk_ids,)
            ).fetchall()
        return {cid: _to_numpy(vec) for cid, vec in rows}

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 20,
        metadata_filter: MetadataFilter | None = None,
        *,
        tenant_id: str | None = None,
        categories: Iterable[str] | None = None,
    ) -> list[tuple[Chunk, float]]:
        from psycopg.rows import dict_row

        qv = np.asarray(query_vector, dtype=np.float32)
        where, params = _filter_sql(tenant_id, categories)
        sql = (
            f"SELECT {_CHUNK_COLUMNS}, 1 - (embedding <=> %s) AS score FROM rag_chunks "
            f"WHERE {where} ORDER BY embedding <=> %s LIMIT %s"
        )
        args = [qv, *params, qv, top_k]

        with self._pool.connection() as conn:
            rows = self._run_ann(conn, sql, args, top_k, dict_row)
            if len(rows) < top_k:
                # Short result: is that because there genuinely are fewer rows, or because
                # HNSW's candidate list was exhausted by the WHERE clause?
                (available,) = conn.execute(
                    f"SELECT count(*) FROM (SELECT 1 FROM rag_chunks WHERE {where} LIMIT %s) t",
                    [*params, top_k],
                ).fetchone()
                if available > len(rows):
                    self.exact_fallbacks += 1
                    logger.info("pgvector_exact_fallback tenant=%s returned=%d available>=%d",
                                tenant_id, len(rows), available)
                    rows = self._run_exact(conn, sql, args, dict_row)

        results = [(_row_to_chunk(r), float(r["score"])) for r in rows]
        if metadata_filter is not None:
            results = [(c, s) for c, s in results if metadata_filter(c)]
        return results

    def _run_ann(self, conn, sql, args, top_k, dict_row):
        with conn.transaction():
            conn.execute(f"SET LOCAL hnsw.ef_search = {max(self.ef_search, int(top_k))}")
            if self._iterative_scan:
                conn.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
            return conn.cursor(row_factory=dict_row).execute(sql, args).fetchall()

    @staticmethod
    def _run_exact(conn, sql, args, dict_row):
        with conn.transaction():
            conn.execute("SET LOCAL enable_indexscan = off")
            conn.execute("SET LOCAL enable_bitmapscan = off")
            return conn.cursor(row_factory=dict_row).execute(sql, args).fetchall()

    def close(self) -> None:
        self._pool.close()


class PgSparseIndex(BaseSparseIndex):
    """Full-text search over the same `rag_chunks` table.

    There is nothing to build: the `tsv` column is generated by Postgres at
    insert time, so `add` is a no-op (and stays correct if two API replicas
    ingest concurrently, unlike an in-process BM25 index)."""

    VOCAB_TTL_SECONDS = 60.0

    def __init__(self, pool):
        self._pool = pool
        self._vocab_cache: dict[str, tuple[float, Counter]] = {}

    def add(self, chunks: list[Chunk]) -> None:
        self._vocab_cache.clear()  # rows were written by the vector store; just drop stale vocab

    def remove_by_doc(self, doc_id: str) -> None:
        with self._pool.connection() as conn:
            conn.execute("DELETE FROM rag_chunks WHERE doc_id = %s", (doc_id,))
        self._vocab_cache.clear()

    def search(
        self,
        query: str,
        top_k: int = 20,
        metadata_filter: MetadataFilter | None = None,
        *,
        tenant_id: str | None = None,
        categories: Iterable[str] | None = None,
    ) -> list[tuple[Chunk, float]]:
        from psycopg.rows import dict_row

        # Tokens are [a-z0-9]+ only, so joining them into a tsquery cannot inject operators.
        terms = sorted(set(tokenize(query)))
        if not terms:
            return []
        where, params = _filter_sql(tenant_id, categories)
        sql = (
            f"SELECT {_CHUNK_COLUMNS}, ts_rank_cd(tsv, q) AS score "
            f"FROM rag_chunks, to_tsquery('english', %s) AS q "
            f"WHERE tsv @@ q AND {where} ORDER BY score DESC LIMIT %s"
        )
        with self._pool.connection() as conn:
            rows = conn.cursor(row_factory=dict_row).execute(sql, [" | ".join(terms), *params, top_k]).fetchall()
        results = [(_row_to_chunk(r), float(r["score"])) for r in rows]
        if metadata_filter is not None:
            results = [(c, s) for c, s in results if metadata_filter(c)]
        return results

    def vocabulary(self, tenant_id: str) -> Counter:
        cached = self._vocab_cache.get(tenant_id)
        now = time.monotonic()
        if cached and now - cached[0] < self.VOCAB_TTL_SECONDS:
            return cached[1]
        counter: Counter = Counter()
        with self._pool.connection() as conn:
            for (text, prefix) in conn.execute(
                "SELECT text, context_prefix FROM rag_chunks WHERE tenant_id = %s", (tenant_id,)
            ):
                counter.update(tokenize(f"{prefix or ''} {text}"))
        self._vocab_cache[tenant_id] = (now, counter)
        return counter


class PgOwnershipStore:
    """Durable (tenant, user) -> document ownership map (drives GDPR erasure/export)."""

    def __init__(self, pool):
        self._pool = pool

    def record(self, user_id: str, doc_id: str, tenant_id: str = "") -> None:
        with self._pool.connection() as conn:
            conn.execute(
                "INSERT INTO rag_doc_owners (tenant_id, user_id, doc_id) VALUES (%s, %s, %s) ON CONFLICT DO NOTHING",
                (tenant_id, user_id, doc_id),
            )

    def docs_for(self, user_id: str, tenant_id: str | None = None) -> set[str]:
        sql, params = "SELECT doc_id FROM rag_doc_owners WHERE user_id = %s", [user_id]
        if tenant_id is not None:
            sql += " AND tenant_id = %s"
            params.append(tenant_id)
        with self._pool.connection() as conn:
            return {r[0] for r in conn.execute(sql, params)}

    def forget_user(self, user_id: str, tenant_id: str | None = None) -> int:
        sql, params = "DELETE FROM rag_doc_owners WHERE user_id = %s", [user_id]
        if tenant_id is not None:
            sql += " AND tenant_id = %s"
            params.append(tenant_id)
        with self._pool.connection() as conn:
            return conn.execute(sql, params).rowcount


class PgApiKeyAuthenticator:
    """API keys persisted in Postgres (hashed). Same interface as the in-memory
    authenticator: `authenticate(token) -> Identity | None`."""

    def __init__(self, pool):
        self._pool = pool

    @staticmethod
    def _hash(token: str) -> str:
        return hashlib.sha256(token.encode("utf-8")).hexdigest()

    def register(self, user_id: str, tenant_id: str, roles: tuple[str, ...] = ()) -> str:
        token = f"sk-{secrets.token_hex(16)}"
        with self._pool.connection() as conn:
            conn.execute(
                "INSERT INTO rag_api_keys (key_hash, user_id, tenant_id, roles) VALUES (%s, %s, %s, %s)",
                (self._hash(token), user_id, tenant_id, list(roles)),
            )
        return token

    def authenticate(self, token: str) -> Identity | None:
        with self._pool.connection() as conn:
            row = conn.execute(
                "SELECT user_id, tenant_id, roles FROM rag_api_keys WHERE key_hash = %s AND NOT revoked",
                (self._hash(token),),
            ).fetchone()
        if row is None:
            return None
        return Identity(user_id=row[0], tenant_id=row[1], roles=tuple(row[2]))

    def revoke(self, token: str) -> bool:
        with self._pool.connection() as conn:
            return conn.execute(
                "UPDATE rag_api_keys SET revoked = TRUE WHERE key_hash = %s AND NOT revoked", (self._hash(token),)
            ).rowcount == 1
