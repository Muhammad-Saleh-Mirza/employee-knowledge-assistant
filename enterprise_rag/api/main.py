"""FastAPI application.

Implements the "authenticated request through guardrails, retrieval,
generation and observability" flow as an HTTP surface: auth is
enforced by an `Authorization: Bearer <api-key>` dependency before any
handler touches retrieval, and feedback/erasure/export endpoints cover
the article's "collect thumbs, ratings, free text" and GDPR sections.
"""
from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from ..bootstrap import System, build_system, seed_demo_tenants
from ..config import SETTINGS
from ..generation.base import build_prompt
from ..observability.tracing import TRACER
from ..types import Identity
from .schemas import (
    Citation,
    ErasureResponse,
    ExportResponse,
    FeedbackRequest,
    QueryRequest,
    QueryResponse,
    StageTimingOut,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("enterprise_rag.api")

_security = HTTPBearer()
_system: System | None = None
_demo_api_keys: dict[str, str] = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    global _system, _demo_api_keys
    _system = build_system()
    _demo_api_keys = seed_demo_tenants(_system)
    logger.info("Demo tenants seeded. API keys: %s", _demo_api_keys)
    yield


app = FastAPI(
    title="Employee Knowledge Assistant",
    description="Reference implementation of an enterprise RAG architecture: auth, guardrails, "
    "hybrid retrieval, reranking, generation, observability and compliance.",
    version="1.0.0",
    lifespan=lifespan,
)


def get_system() -> System:
    if _system is None:
        raise HTTPException(status_code=503, detail="System not initialized yet.")
    return _system


def get_identity(
    credentials: HTTPAuthorizationCredentials = Depends(_security),
    system: System = Depends(get_system),
) -> Identity:
    identity = system.authenticator.authenticate(credentials.credentials)
    if identity is None:
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")
    return identity


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/v1/demo-keys")
def demo_keys() -> dict:
    """Convenience endpoint so this project is runnable end-to-end without
    a separate provisioning step. Never do this in a real deployment —
    API keys belong behind a proper identity provider, not a GET route.
    """
    return _demo_api_keys


@app.post("/v1/query", response_model=QueryResponse)
async def query(
    payload: QueryRequest,
    identity: Identity = Depends(get_identity),
    system: System = Depends(get_system),
) -> QueryResponse:
    response = await system.pipeline.answer(payload.query, identity, use_cache=payload.use_cache)
    return QueryResponse(
        trace_id=response.trace_id,
        query=response.query,
        rewritten_query=response.rewritten_query,
        answer=response.answer,
        citations=[Citation(**c) for c in response.citations],
        guardrail_blocked=response.guardrail_blocked,
        block_reasons=response.block_reasons,
        total_latency_ms=round(response.total_latency_ms, 2),
        stage_timings=[
            StageTimingOut(
                name=t.name,
                blocking=t.blocking,
                duration_ms=round(t.duration_ms, 2),
                budget_ms=t.budget_ms,
                over_budget=t.over_budget,
            )
            for t in response.stage_timings
        ],
    )


@app.post("/v1/query/stream")
async def query_stream(
    payload: QueryRequest,
    identity: Identity = Depends(get_identity),
    system: System = Depends(get_system),
) -> StreamingResponse:
    """Streams the generation stage only, after every blocking guardrail
    and the retrieval/rerank stages have already completed — matching the
    article's rule: "non-blocking checks continue in parallel — provided
    every blocking guardrail has executed before streaming starts."
    """
    guard = system.pipeline.input_guardrail.check(payload.query)
    if not guard.allowed:
        async def blocked():
            yield json.dumps({"error": "blocked", "reasons": guard.reasons}) + "\n"

        return StreamingResponse(blocked(), media_type="application/x-ndjson")

    from ..observability.evaluators import ChunkVerdict, score_chunk_relevance
    from ..rewriter import rewrite_query

    rewrite = rewrite_query(guard.redacted_text or payload.query)
    from ..retrieval.spellcheck import correct_query

    vocab = system.retriever.sparse_index.vocabulary(identity.tenant_id)
    search_query = correct_query(rewrite.rewritten_query, vocab)[0]
    subqueries = [correct_query(sq, vocab)[0] for sq in rewrite.subqueries]
    retrieved = await system.pipeline.retrieve_all(search_query, subqueries, identity)
    reranked = system.pipeline.reranker.rerank(
        search_query, retrieved, top_n=SETTINGS.retrieval.max_context_chunks
    )

    # Same grounding gate as the non-streaming path (pipeline.py): don't
    # start streaming a generated answer over context that isn't actually
    # relevant. Duplicated here rather than shared because the streaming
    # response has to start emitting before RagPipeline.answer would
    # return — see the "known limitations" note in the README about this
    # duplication being the one piece of the pipeline logic that isn't
    # single-sourced.
    tenant_stopwords = frozenset({identity.tenant_id.lower()})
    gate_verdicts = (
        score_chunk_relevance(
            search_query, reranked, ratio_threshold=0.12, min_overlap=2, extra_stopwords=tenant_stopwords
        )
        if reranked
        else []
    )
    relevant = [sc for sc, v in zip(reranked, gate_verdicts) if v == ChunkVerdict.RELEVANT]

    if not relevant:
        async def not_found():
            yield "I couldn't find anything in the knowledge base that directly answers this question."

        return StreamingResponse(not_found(), media_type="text/plain")

    context_blocks = [sc.chunk.parent_window or sc.chunk.text for sc in relevant]
    prompt = build_prompt(search_query, context_blocks)

    async def token_stream():
        for token in system.pipeline.generator.stream(prompt):
            yield token

    return StreamingResponse(token_stream(), media_type="text/plain")


@app.post("/v1/feedback")
def feedback(payload: FeedbackRequest, identity: Identity = Depends(get_identity)) -> dict:
    """Per the article: "Collect thumbs, ratings, and free text, then
    diagnose whether failures came from retrieval, generation, or data.
    Fixing data pays most; add each fixed query to the test suite." This
    endpoint just persists the signal — see eval/gold_set.py for where a
    fixed query graduates into the regression test suite.
    """
    log_path = Path("./.index/feedback.jsonl")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"user_id": identity.user_id, **payload.model_dump()}) + "\n")
    return {"status": "recorded"}


@app.delete("/v1/gdpr/user/{user_id}", response_model=ErasureResponse)
def erase_user(user_id: str, system: System = Depends(get_system)) -> ErasureResponse:
    """GDPR Article 17 (right to erasure)."""
    report = system.compliance.erase_user(user_id)
    return ErasureResponse(**report.__dict__)


@app.get("/v1/gdpr/user/{user_id}/export", response_model=ExportResponse)
def export_user(user_id: str, system: System = Depends(get_system)) -> ExportResponse:
    """GDPR Article 20 (data portability)."""
    return ExportResponse(payload=system.compliance.export_user(user_id))


@app.get("/v1/trace/{trace_id}")
def get_trace(trace_id: str) -> dict:
    spans = TRACER.spans_for_trace(trace_id)
    return {"trace_id": trace_id, "spans": [s.to_dict() for s in spans]}
