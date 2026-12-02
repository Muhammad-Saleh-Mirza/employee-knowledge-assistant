"""The end-to-end RAG pipeline: auth -> input guardrail -> query rewrite
-> retrieval -> rerank -> generation -> output guardrail -> response,
with the observability/eval stages pushed off the critical path.

This module is the direct implementation of the article's architecture
diagram and its latency-budget section. Two design choices carry that
section's argument through into code:

1. Every stage is wrapped in `StageTiming` and checked against
   `SETTINGS.latency` as it runs, not after the fact — an over-budget
   stage is flagged the moment it happens, in the trace, rather than
   discovered later by aggregating logs.
2. Evaluation and logging (`EvaluatorSuite`) run in a fire-and-forget
   asyncio task *after* the response object is constructed, exactly as
   "logging, evaluation and feedback collection can all run after the
   response has been delivered... moving them off the critical path is
   usually the largest single latency win available."
"""
from __future__ import annotations

import asyncio
import dataclasses
import logging

from .cache import SemanticCache
from .config import SETTINGS
from .encoders.base import BaseEncoder
from .generation.base import BaseGenerator, build_prompt
from .guardrails.input_guardrail import InputGuardrail
from .guardrails.output_guardrail import OutputGuardrail
from .observability.evaluators import ChunkVerdict, EvaluatorSuite, score_chunk_relevance
from .observability.tracing import TRACER
from .retrieval.reranker import BaseReranker
from .retrieval.retriever import Retriever
from .retrieval.spellcheck import correct_query
from .rewriter import rewrite_query
from .store.history_store import HistoryStore
from .types import Identity, RagResponse, ScoredChunk, StageTiming, new_id

logger = logging.getLogger("enterprise_rag.pipeline")


class RagPipeline:
    def __init__(
        self,
        encoder: BaseEncoder,
        retriever: Retriever,
        reranker: BaseReranker,
        generator: BaseGenerator,
        input_guardrail: InputGuardrail | None = None,
        output_guardrail: OutputGuardrail | None = None,
        history_store: HistoryStore | None = None,
        cache: SemanticCache | None = None,
        evaluator_suite: EvaluatorSuite | None = None,
        fallback_generator: BaseGenerator | None = None,
    ):
        self.encoder = encoder
        self.retriever = retriever
        self.reranker = reranker
        self.generator = generator
        self.input_guardrail = input_guardrail or InputGuardrail()
        self.output_guardrail = output_guardrail or OutputGuardrail()
        self.history_store = history_store
        self.cache = cache
        self.evaluator_suite = evaluator_suite or EvaluatorSuite()
        # Used only when the primary generator raises (LLM outage, timeout, rate limit):
        # a cheap extractive answer from the same retrieved context beats a 500.
        self.fallback_generator = fallback_generator

    async def answer(self, query: str, identity: Identity, use_cache: bool = True) -> RagResponse:
        trace_id = new_id("trace")
        timings: list[StageTiming] = []
        budget = SETTINGS.latency
        degraded = False

        def start(name: str, blocking: bool, budget_ms: int | None) -> StageTiming:
            import time

            t = StageTiming(name=name, blocking=blocking, started_at=time.perf_counter(), budget_ms=budget_ms)
            timings.append(t)
            return t

        def finish(t: StageTiming) -> None:
            import time

            t.ended_at = time.perf_counter()
            if t.over_budget:
                logger.warning(
                    "stage_over_budget trace_id=%s stage=%s duration_ms=%.1f budget_ms=%s",
                    trace_id, t.name, t.duration_ms, t.budget_ms,
                )

        # --- 1. Input guardrail (blocking) ---
        span = TRACER.start_span(trace_id, "input_guardrail", "guardrail")
        t = start("input_guardrail", True, budget.input_guardrail_ms)
        guard_result = self.input_guardrail.check(query)
        finish(t)
        TRACER.end_span(span)
        if not guard_result.allowed:
            return RagResponse(
                trace_id=trace_id,
                query=query,
                rewritten_query=None,
                answer="This request was blocked by an input safety check.",
                citations=[],
                retrieved_chunks=[],
                stage_timings=timings,
                guardrail_blocked=True,
                block_reasons=guard_result.reasons,
                total_latency_ms=sum(x.duration_ms for x in timings),
            )
        effective_query = guard_result.redacted_text or query

        # --- 2. History-aware, confidence-gated query rewrite (blocking) ---
        history = self.history_store.history_for_user(identity.user_id, limit=3) if self.history_store else []
        t = start("query_rewrite", True, budget.query_rewrite_ms)
        rewrite = rewrite_query(effective_query, has_history=bool(history))
        finish(t)
        search_query = rewrite.rewritten_query
        # Fix misspellings against this tenant's own vocabulary so a typo'd
        # query term doesn't silently drop out of both indexes.
        vocab = await asyncio.to_thread(self.retriever.sparse_index.vocabulary, identity.tenant_id)
        search_query, corrections = correct_query(search_query, vocab)
        subqueries = [correct_query(sq, vocab)[0] for sq in rewrite.subqueries]
        if corrections:
            logger.info("spelling_corrected trace_id=%s corrections=%s", trace_id, corrections)

        # --- Cache check (skips retrieval + generation entirely on a hit) ---
        query_vector = (await asyncio.to_thread(self.encoder.encode_query, [search_query]))[0]
        if use_cache and self.cache is not None:
            cached = self.cache.get(search_query, query_vector, namespace=identity.tenant_id)
            if cached is not None:
                # Copy rather than mutate: the cache hands out one shared object.
                return dataclasses.replace(cached, trace_id=trace_id, cached=True)

        # --- 3. Retrieval: dense + sparse fan out concurrently (blocking) ---
        # Decomposed subqueries (from the rewriter's `_decompose`, e.g. a
        # "compare X and Y" query split into one retrieval per side) fan
        # out the same way the article describes for
        # LlamaIndex's SubQuestionQueryEngine: retrieve each subquery
        # concurrently, then merge into one candidate pool before rerank,
        # rather than only ever searching the un-decomposed query.
        t = start("retrieval", True, budget.retrieval_ms)
        retrieved = await self.retrieve_all(search_query, subqueries, identity)
        finish(t)

        # --- 4. Reranking (blocking) ---
        t = start("reranking", True, budget.reranking_ms)
        top_n = SETTINGS.retrieval.max_context_chunks
        # Rerankers (esp. cross-encoders) are CPU/GPU-bound and synchronous: run them in a
        # worker thread so one slow request cannot stall the event loop for everyone.
        reranked = (
            await asyncio.to_thread(self.reranker.rerank, search_query, retrieved, top_n)
            if retrieved
            else []
        )
        finish(t)

        # --- 4b. Grounding gate: abstain rather than answer off weak context ---
        # This is FP1 ("Documents can't answer the question; the system
        # answers anyway") made preventable: score Chunk Relevance on the
        # reranked set (the same heuristic the async evaluators use — see
        # observability/evaluators.py) *before* spending a generation call.
        # If nothing survives, skip generation outright rather than let an
        # extractive/LLM generator confidently stitch together an answer
        # from context that doesn't actually address the question. This
        # also means a query the corpus can't answer costs one retrieval
        # call, not a full generation call.
        tenant_stopwords = frozenset({identity.tenant_id.lower()})
        gate_verdicts = (
            score_chunk_relevance(
                search_query, reranked, ratio_threshold=0.12, min_overlap=2, extra_stopwords=tenant_stopwords
            )
            if reranked
            else []
        )
        relevant_reranked = [sc for sc, verdict in zip(reranked, gate_verdicts) if verdict == ChunkVerdict.RELEVANT]

        if not relevant_reranked:
            t = start("generation", True, budget.generation_ttft_ms)
            answer_text = (
                "I couldn't find anything in the knowledge base that directly answers this question."
            )
            finish(t)
            reranked = []
            context_blocks: list[str] = []
        else:
            # --- 5. Generation (blocking to first token; here, to completion) ---
            context_blocks = [sc.chunk.parent_window or sc.chunk.text for sc in relevant_reranked]
            prompt = build_prompt(search_query, context_blocks)
            t = start("generation", True, budget.generation_ttft_ms)
            try:
                answer_text = await asyncio.to_thread(self.generator.generate, prompt)
            except Exception:  # noqa: BLE001 - any provider failure should degrade, not 500
                logger.exception("generation_failed trace_id=%s generator=%s", trace_id, self.generator.name)
                if self.fallback_generator is None:
                    raise
                degraded = True
                answer_text = await asyncio.to_thread(self.fallback_generator.generate, prompt)
            finish(t)
            reranked = relevant_reranked

        # --- 6. Output guardrail (blocking rails only) ---
        # Skipped when the grounding gate already abstained: there is no
        # generated content to check, and running a context-adherence
        # check against an empty context would score 0.0 by construction
        # and misreport a clean "not found" as a failed safety check.
        t = start("output_guardrail", True, budget.output_guardrail_ms)
        if relevant_reranked:
            context_joined = "\n".join(context_blocks)
            out_guard = self.output_guardrail.check(answer_text, context_joined)
            if not out_guard.allowed:
                answer_text = (
                    "I found relevant information but the drafted answer failed a safety/brand check "
                    f"({', '.join(out_guard.reasons)}). Please rephrase or contact support."
                )
        finish(t)

        citations = [
            {
                "chunk_id": sc.chunk.chunk_id,
                "doc_id": sc.chunk.doc_id,
                "source_path": sc.chunk.metadata.get("source_path"),
                "score": round(sc.final_score, 4),
            }
            for sc in reranked
        ]

        response = RagResponse(
            trace_id=trace_id,
            query=query,
            rewritten_query=search_query if (rewrite.rewritten or corrections) else None,
            answer=answer_text,
            citations=citations,
            retrieved_chunks=reranked,
            stage_timings=timings,
            total_latency_ms=sum(x.duration_ms for x in timings),
            abstained=not relevant_reranked,
            degraded=degraded,
        )

        if self.history_store is not None:
            self.history_store.add_turn(
                trace_id, identity.user_id, identity.tenant_id, query, answer_text,
                {"rewritten": rewrite.rewritten, "num_chunks": len(reranked)},
            )
        if use_cache and self.cache is not None:
            self.cache.put(search_query, query_vector, response, namespace=identity.tenant_id)

        # --- 7. Evaluation & logging: off the critical path ---
        asyncio.create_task(
            self._evaluate_async(trace_id, search_query, reranked, answer_text, tenant_stopwords)
        )

        return response

    async def retrieve_all(self, main_query: str, subqueries: list[str], identity: Identity) -> list[ScoredChunk]:
        """Fan out retrieval across the main (rewritten) query and any
        decomposed subqueries concurrently, then merge into one
        deduplicated candidate pool ranked by each chunk's best score
        across queries. Falls back to a single retrieval call when there
        are no subqueries, so the common case pays no extra cost.
        """
        queries = [main_query, *subqueries]
        results = await asyncio.gather(*(self.retriever.retrieve(q, identity) for q in queries))

        best_by_chunk_id: dict[str, ScoredChunk] = {}
        for result_set in results:
            for sc in result_set:
                existing = best_by_chunk_id.get(sc.chunk.chunk_id)
                if existing is None or sc.final_score > existing.final_score:
                    best_by_chunk_id[sc.chunk.chunk_id] = sc

        merged = list(best_by_chunk_id.values())
        merged.sort(key=lambda sc: sc.final_score, reverse=True)
        return merged

    async def _evaluate_async(
        self,
        trace_id: str,
        query: str,
        chunks: list[ScoredChunk],
        answer: str,
        extra_stopwords: frozenset[str] = frozenset(),
    ) -> None:
        try:
            evaluation = self.evaluator_suite.run(query, chunks, answer, extra_stopwords=extra_stopwords)
            span = TRACER.start_span(trace_id, "evaluation", "evaluator", metadata=evaluation.as_dict())
            TRACER.end_span(span)
        except Exception:  # noqa: BLE001 - evaluation must never break the response path
            logger.exception("evaluation_failed trace_id=%s", trace_id)
