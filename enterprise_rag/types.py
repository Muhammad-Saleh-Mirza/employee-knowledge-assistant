"""Shared data types used across the pipeline."""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


@dataclass
class Identity:
    """Result of authentication. Flows downstream as a metadata filter,
    per "Identity becomes the metadata filter scoping retrieval per tenant."
    """

    user_id: str
    tenant_id: str
    roles: tuple[str, ...] = ()
    scopes: tuple[str, ...] = ()


@dataclass
class Document:
    doc_id: str
    tenant_id: str
    title: str
    text: str
    source_path: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    tenant_id: str
    text: str
    context_prefix: str = ""
    position: int = 0
    parent_window: str | None = None  # sentence-window / small-to-big parent text
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def embedding_text(self) -> str:
        """What actually gets embedded: context prefix + chunk body.

        This is the cheap version of Anthropic's contextual retrieval:
        prepend a short piece of context (doc title / section heading)
        to each chunk before embedding so an isolated chunk doesn't lose
        its referents.
        """
        if self.context_prefix:
            return f"{self.context_prefix}\n\n{self.text}"
        return self.text


class FailurePoint(str, Enum):
    """The seven RAG failure points (Barnett et al.), used to label
    evaluation results so failures can be triaged at the stage they
    actually originate from instead of starting at the system prompt.
    """

    FP1_MISSING_CONTENT = "missing_content"
    FP2_MISSED_TOP_RANKED = "missed_top_ranked"
    FP3_NOT_IN_CONTEXT = "not_in_context"
    FP4_NOT_EXTRACTED = "not_extracted"
    FP5_WRONG_FORMAT = "wrong_format"
    FP6_INCORRECT_SPECIFICITY = "incorrect_specificity"
    FP7_INCOMPLETE = "incomplete"
    NONE = "none"


@dataclass
class ScoredChunk:
    chunk: Chunk
    dense_score: float = 0.0
    sparse_score: float = 0.0
    fused_score: float = 0.0
    rerank_score: float | None = None

    @property
    def final_score(self) -> float:
        return self.rerank_score if self.rerank_score is not None else self.fused_score


@dataclass
class GuardrailResult:
    allowed: bool
    reasons: list[str] = field(default_factory=list)
    redacted_text: str | None = None


@dataclass
class StageTiming:
    name: str
    blocking: bool
    started_at: float
    ended_at: float | None = None
    budget_ms: int | None = None

    @property
    def duration_ms(self) -> float:
        end = self.ended_at if self.ended_at is not None else time.perf_counter()
        return (end - self.started_at) * 1000

    @property
    def over_budget(self) -> bool:
        return self.budget_ms is not None and self.duration_ms > self.budget_ms


@dataclass
class RagResponse:
    trace_id: str
    query: str
    rewritten_query: str | None
    answer: str
    citations: list[dict[str, Any]]
    retrieved_chunks: list[ScoredChunk]
    stage_timings: list[StageTiming]
    guardrail_blocked: bool = False
    block_reasons: list[str] = field(default_factory=list)
    total_latency_ms: float = 0.0
    abstained: bool = False  # grounding gate found nothing relevant, so no answer was generated
    cached: bool = False  # served from the semantic cache
    degraded: bool = False  # the LLM call failed; answer came from the extractive fallback
