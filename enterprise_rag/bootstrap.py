"""Wires every component into one running system.

Single place that answers "how does an encoder become a pipeline" for
the API, the eval harness, and the tests, so all three exercise the
same wiring instead of three slightly different ones.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .auth import ApiKeyAuthenticator
from .cache import SemanticCache
from .compliance import ComplianceManager
from .config import CORPUS_DIR, INDEX_DIR, SETTINGS
from .encoders import get_encoder
from .encoders.base import BaseEncoder
from .generation import get_generator
from .ingestion.loader import load_markdown_corpus
from .ingestion.pipeline import IngestionPipeline
from .observability.evaluators import EvaluatorSuite
from .pipeline import RagPipeline
from .retrieval.reranker import get_reranker
from .retrieval.retriever import Retriever
from .retrieval.sparse_index import SparseIndex
from .store.history_store import HistoryStore
from .store.object_store import DocumentObjectStore
from .store.base import BaseSparseIndex, BaseVectorStore
from .store.vector_store import VectorStore


@dataclass
class System:
    encoder: BaseEncoder
    vector_store: BaseVectorStore
    sparse_index: BaseSparseIndex
    object_store: DocumentObjectStore
    history_store: HistoryStore
    retriever: Retriever
    ingestion: IngestionPipeline
    compliance: ComplianceManager
    cache: SemanticCache
    authenticator: ApiKeyAuthenticator
    pipeline: RagPipeline
    pg_pool: object | None = None  # psycopg_pool.ConnectionPool when the pgvector backend is active

    @property
    def backend(self) -> str:
        return "pgvector" if self.pg_pool is not None else "memory"

    def is_ready(self) -> bool:
        """Readiness: can this process actually serve queries right now?"""
        if self.pg_pool is not None:
            from .store.pg import ping

            return ping(self.pg_pool)
        return True

    def close(self) -> None:
        self.history_store.close()
        if self.pg_pool is not None:
            self.pg_pool.close()


def build_system(
    *,
    encoder_backend: str | None = None,
    generator_backend: str | None = None,
    reranker_backend: str | None = None,
    vector_backend: str | None = None,
    database_url: str | None = None,
    index_dir: Path | None = None,
    encoder: BaseEncoder | None = None,
) -> System:
    index_dir = index_dir or INDEX_DIR
    encoder = encoder or get_encoder(encoder_backend)
    vector_backend = vector_backend or SETTINGS.vector_backend
    object_store = DocumentObjectStore(index_dir / "documents")
    history_store = HistoryStore(index_dir / "history.db")
    cache = SemanticCache()

    pg_pool = None
    ownership = None
    authenticator: ApiKeyAuthenticator
    if vector_backend == "memory":
        vector_store: BaseVectorStore = VectorStore()
        sparse_index: BaseSparseIndex = SparseIndex()
        authenticator = ApiKeyAuthenticator()
    elif vector_backend == "pgvector":
        from .store.pg import PgApiKeyAuthenticator, PgOwnershipStore, PgSparseIndex, PgVectorStore, create_pool

        url = database_url or SETTINGS.database_url
        if not url:
            raise RuntimeError("RAG_VECTOR_BACKEND=pgvector requires DATABASE_URL (e.g. postgresql://user:pass@host/db).")
        if not encoder.stateless:
            raise RuntimeError(
                f"The {encoder.name!r} encoder is fitted on the corpus at startup, so its vectors would not "
                "match what is already stored in Postgres after a restart. Use a pretrained encoder "
                "(RAG_ENCODER_BACKEND=sentence-transformers or openai) with the pgvector backend."
            )
        pg_pool = create_pool(url, SETTINGS.pg_pool_min, SETTINGS.pg_pool_max)
        vector_store = PgVectorStore(
            pg_pool, dim=encoder.dim, hnsw_ef_search=SETTINGS.hnsw_ef_search,
            hnsw_m=SETTINGS.hnsw_m, hnsw_ef_construction=SETTINGS.hnsw_ef_construction,
        )
        sparse_index = PgSparseIndex(pg_pool)
        ownership = PgOwnershipStore(pg_pool)
        authenticator = PgApiKeyAuthenticator(pg_pool)
    else:
        raise ValueError(f"Unknown vector backend: {vector_backend!r} (expected 'memory' or 'pgvector')")

    retriever = Retriever(encoder, vector_store, sparse_index)
    compliance = ComplianceManager(object_store, vector_store, sparse_index, history_store, cache, ownership)
    ingestion = IngestionPipeline(encoder, vector_store, sparse_index, object_store, retriever, compliance)

    reranker = get_reranker(reranker_backend or SETTINGS.reranker_backend)
    generator = get_generator(generator_backend)
    fallback_generator = None if generator.name == "template" else get_generator("template")
    pipeline = RagPipeline(
        encoder=encoder,
        retriever=retriever,
        reranker=reranker,
        generator=generator,
        history_store=history_store,
        cache=cache,
        evaluator_suite=EvaluatorSuite(),
        fallback_generator=fallback_generator,
    )

    return System(
        encoder=encoder,
        vector_store=vector_store,
        sparse_index=sparse_index,
        object_store=object_store,
        history_store=history_store,
        retriever=retriever,
        ingestion=ingestion,
        compliance=compliance,
        cache=cache,
        authenticator=authenticator,
        pipeline=pipeline,
        pg_pool=pg_pool,
    )


def seed_demo_tenants(system: System) -> dict[str, str]:
    """Loads the sample corpus for the two demo tenants (`acme`, `globex`)
    and registers one API key per tenant. Returns {tenant_id: api_key}.
    """
    api_keys: dict[str, str] = {}
    for tenant_dir in sorted(CORPUS_DIR.iterdir()):
        if not tenant_dir.is_dir():
            continue
        tenant_id = tenant_dir.name
        # Idempotent: a persistent store already holding this tenant's data must not
        # get a second copy (doc ids are random) every time the app restarts.
        already_loaded = system.vector_store.count_for_tenant(tenant_id) > 0
        if not already_loaded:
            docs = load_markdown_corpus(tenant_dir, tenant_id)
            for doc in docs:
                doc.metadata["category"] = doc.metadata.get("category", tenant_dir.name)
            system.ingestion.ingest(docs, owner_user_id=f"{tenant_id}-demo-user")
        api_keys[tenant_id] = system.authenticator.register(
            user_id=f"{tenant_id}-demo-user", tenant_id=tenant_id, roles=("member",)
        )
    return api_keys
