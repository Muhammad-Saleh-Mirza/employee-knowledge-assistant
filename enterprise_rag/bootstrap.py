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
from .store.vector_store import VectorStore


@dataclass
class System:
    encoder: BaseEncoder
    vector_store: VectorStore
    sparse_index: SparseIndex
    object_store: DocumentObjectStore
    history_store: HistoryStore
    retriever: Retriever
    ingestion: IngestionPipeline
    compliance: ComplianceManager
    cache: SemanticCache
    authenticator: ApiKeyAuthenticator
    pipeline: RagPipeline


def build_system(
    *,
    encoder_backend: str | None = None,
    generator_backend: str | None = None,
    reranker_backend: str | None = None,
    index_dir: Path | None = None,
) -> System:
    index_dir = index_dir or INDEX_DIR
    encoder = get_encoder(encoder_backend)
    vector_store = VectorStore()
    sparse_index = SparseIndex()
    object_store = DocumentObjectStore(index_dir / "documents")
    history_store = HistoryStore(index_dir / "history.db")
    cache = SemanticCache()

    retriever = Retriever(encoder, vector_store, sparse_index)
    compliance = ComplianceManager(object_store, vector_store, sparse_index, history_store, cache)
    ingestion = IngestionPipeline(encoder, vector_store, sparse_index, object_store, retriever, compliance)

    reranker = get_reranker(reranker_backend or SETTINGS.reranker_backend)
    generator = get_generator(generator_backend)
    authenticator = ApiKeyAuthenticator()

    pipeline = RagPipeline(
        encoder=encoder,
        retriever=retriever,
        reranker=reranker,
        generator=generator,
        history_store=history_store,
        cache=cache,
        evaluator_suite=EvaluatorSuite(),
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
        docs = load_markdown_corpus(tenant_dir, tenant_id)
        for doc in docs:
            category = Path(doc.source_path).parent.name
            doc.metadata["category"] = doc.metadata.get("category", tenant_dir.name)
        system.ingestion.ingest(docs, owner_user_id=f"{tenant_id}-demo-user")
        api_keys[tenant_id] = system.authenticator.register(
            user_id=f"{tenant_id}-demo-user", tenant_id=tenant_id, roles=("member",)
        )
    return api_keys
