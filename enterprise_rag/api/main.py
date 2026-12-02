"""FastAPI application.

Implements the "authenticated request through guardrails, retrieval,
generation and observability" flow as an HTTP surface: auth is
enforced by an `Authorization: Bearer <api-key>` dependency before any
handler touches retrieval, and feedback/erasure/export endpoints cover
the article's "collect thumbs, ratings, free text" and GDPR sections.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.concurrency import iterate_in_threadpool
from fastapi.responses import StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from ..bootstrap import System, build_system, seed_demo_tenants
from ..config import SETTINGS
from ..generation.base import build_prompt
from ..observability.tracing import TRACER
from . import metrics
from .ratelimit import SlidingWindowRateLimiter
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


_rate_limiter = SlidingWindowRateLimiter(SETTINGS.rate_limit_per_minute)


def _warmup(system: System) -> None:
    """Load model weights now, not on the first user's request."""
    system.encoder.warmup()
    system.pipeline.reranker.warmup()


@asynccontextmanager
async def lifespan(_: FastAPI):
    global _system, _demo_api_keys
    _system = build_system()
    await asyncio.to_thread(_warmup, _system)
    if SETTINGS.seed_demo_data:
        _demo_api_keys = await asyncio.to_thread(seed_demo_tenants, _system)
        # Never log the keys themselves: logs are shipped and retained.
        logger.info("Demo tenants seeded: %s (keys available at /v1/demo-keys: %s)",
                    sorted(_demo_api_keys), SETTINGS.enable_demo_keys)
    logger.info("Started: env=%s vector_backend=%s encoder=%s reranker=%s",
                SETTINGS.env, _system.backend, _system.encoder.name, type(_system.pipeline.reranker).__name__)
    yield
    _system.close()
    _system = None
    _demo_api_keys = {}


app = FastAPI(
    title="Employee Knowledge Assistant",
    description="Multi-tenant RAG service: auth, guardrails, hybrid retrieval, reranking, "
    "generation, observability and GDPR compliance.",
    version="1.1.0",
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


def rate_limited_identity(identity: Identity = Depends(get_identity)) -> Identity:
    """Authenticate, then charge the request against the caller's rate-limit window."""
    allowed, retry_after = _rate_limiter.allow(f"{identity.tenant_id}:{identity.user_id}")
    if not allowed:
        metrics.RATE_LIMITED.inc()
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded.",
            headers={"Retry-After": str(int(retry_after) + 1)},
        )
    return identity


def authorize_subject(user_id: str, identity: Identity) -> None:
    """A user may act on their own data; a tenant admin may act on any user in their tenant."""
    if identity.user_id != user_id and "admin" not in identity.roles:
        raise HTTPException(status_code=403, detail="You may only access your own data (or be a tenant admin).")


@app.middleware("http")
async def request_context(request: Request, call_next):
    """Attach a request id (honouring an inbound one) and write one access-log line."""
    request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
    started = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        logger.exception("unhandled_error request_id=%s path=%s", request_id, request.url.path)
        raise
    response.headers["X-Request-ID"] = request_id
    logger.info(
        "request request_id=%s method=%s path=%s status=%s duration_ms=%.1f",
        request_id, request.method, request.url.path, response.status_code,
        (time.perf_counter() - started) * 1000,
    )
    return response


@app.get("/health")
def health() -> dict:
    """Liveness: the process is up. Says nothing about dependencies."""
    return {"status": "ok"}


@app.get("/ready")
async def ready(response: Response, system: System = Depends(get_system)) -> dict:
    """Readiness: can this instance serve traffic (database reachable, etc.)?
    Load balancers / Kubernetes use this to stop routing to a sick replica."""
    ok = await asyncio.to_thread(system.is_ready)
    if not ok:
        response.status_code = 503
    return {"status": "ready" if ok else "unavailable", "vector_backend": system.backend}


@app.get("/metrics")
def prometheus_metrics() -> Response:
    body, content_type = metrics.render()
    return Response(content=body, media_type=content_type)


@app.get("/v1/demo-keys")
def demo_keys() -> dict:
    """Convenience endpoint so the project is runnable end-to-end without a
    provisioning step. Disabled when RAG_ENV=production (returns 404): API
    keys belong behind an identity provider, never behind a GET route."""
    if not SETTINGS.enable_demo_keys:
        raise HTTPException(status_code=404, detail="Not found.")
    return _demo_api_keys


@app.post("/v1/query", response_model=QueryResponse)
async def query(
    payload: QueryRequest,
    identity: Identity = Depends(rate_limited_identity),
    system: System = Depends(get_system),
) -> QueryResponse:
    response = await system.pipeline.answer(payload.query, identity, use_cache=payload.use_cache)
    metrics.record_query(response)
    return QueryResponse(
        trace_id=response.trace_id,
        query=response.query,
        rewritten_query=response.rewritten_query,
        answer=response.answer,
        citations=[Citation(**c) for c in response.citations],
        guardrail_blocked=response.guardrail_blocked,
        block_reasons=response.block_reasons,
        total_latency_ms=round(response.total_latency_ms, 2),
        abstained=response.abstained,
        cached=response.cached,
        degraded=response.degraded,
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
    identity: Identity = Depends(rate_limited_identity),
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

    vocab = await asyncio.to_thread(system.retriever.sparse_index.vocabulary, identity.tenant_id)
    search_query = correct_query(rewrite.rewritten_query, vocab)[0]
    subqueries = [correct_query(sq, vocab)[0] for sq in rewrite.subqueries]
    retrieved = await system.pipeline.retrieve_all(search_query, subqueries, identity)
    reranked = await asyncio.to_thread(
        system.pipeline.reranker.rerank, search_query, retrieved, SETTINGS.retrieval.max_context_chunks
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
        # The generator is a blocking iterator (network I/O per token); iterate it in the
        # threadpool so streaming one answer does not freeze every other request.
        async for token in iterate_in_threadpool(system.pipeline.generator.stream(prompt)):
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
async def erase_user(
    user_id: str,
    identity: Identity = Depends(get_identity),
    system: System = Depends(get_system),
) -> ErasureResponse:
    """GDPR Article 17 (right to erasure). Authenticated; a user may erase their
    own data, a tenant admin any user in their own tenant. Never crosses tenants."""
    authorize_subject(user_id, identity)
    report = await asyncio.to_thread(system.compliance.erase_user, user_id, identity.tenant_id)
    logger.info("gdpr_erasure actor=%s tenant=%s subject=%s docs=%d chunks=%d",
                identity.user_id, identity.tenant_id, user_id, report.documents_removed, report.chunks_removed)
    return ErasureResponse(**report.__dict__)


@app.get("/v1/gdpr/user/{user_id}/export", response_model=ExportResponse)
async def export_user(
    user_id: str,
    identity: Identity = Depends(get_identity),
    system: System = Depends(get_system),
) -> ExportResponse:
    """GDPR Article 20 (data portability). Same authorization rule as erasure."""
    authorize_subject(user_id, identity)
    payload = await asyncio.to_thread(system.compliance.export_user, user_id, identity.tenant_id)
    return ExportResponse(payload=payload)


@app.get("/v1/trace/{trace_id}")
def get_trace(trace_id: str, identity: Identity = Depends(get_identity)) -> dict:
    spans = TRACER.spans_for_trace(trace_id)
    return {"trace_id": trace_id, "spans": [s.to_dict() for s in spans]}
