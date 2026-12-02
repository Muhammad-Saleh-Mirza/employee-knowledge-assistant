from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000)
    use_cache: bool = True


class Citation(BaseModel):
    chunk_id: str
    doc_id: str
    source_path: str | None
    score: float


class StageTimingOut(BaseModel):
    name: str
    blocking: bool
    duration_ms: float
    budget_ms: int | None
    over_budget: bool


class QueryResponse(BaseModel):
    trace_id: str
    query: str
    rewritten_query: str | None
    answer: str
    citations: list[Citation]
    guardrail_blocked: bool
    block_reasons: list[str]
    total_latency_ms: float
    abstained: bool = False
    cached: bool = False
    degraded: bool = False
    stage_timings: list[StageTimingOut]


class FeedbackRequest(BaseModel):
    trace_id: str
    rating: int = Field(..., ge=-1, le=1)  # -1 thumbs down, 0 neutral, 1 thumbs up
    comment: str | None = None


class ErasureResponse(BaseModel):
    user_id: str
    documents_removed: int
    chunks_removed: int
    history_rows_removed: int
    cache_cleared: bool


class ExportResponse(BaseModel):
    payload: dict[str, Any]
