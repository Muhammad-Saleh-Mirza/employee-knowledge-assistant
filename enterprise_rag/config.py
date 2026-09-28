"""Central configuration for the enterprise RAG pipeline.

Every tunable referenced in the architecture write-up (encoder choice,
chunk size, fusion alpha, latency budgets, evaluator set, ...) lives here
so the whole system can be re-tuned from one place, and so latency
budgets are declared up front rather than discovered in production.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
INDEX_DIR = PROJECT_ROOT / ".index"
CORPUS_DIR = DATA_DIR / "corpus"


@dataclass(frozen=True)
class LatencyBudget:
    """Per-stage latency budgets in milliseconds.

    Mirrors the "illustrative budget for a two-second target" table:
    each stage declares whether it blocks the response, and the pipeline
    (see `pipeline.py`) measures actual wall time against this and emits
    a structured warning the moment a stage runs over budget, instead of
    silently eating the overage.
    """

    input_guardrail_ms: int = 100
    query_rewrite_ms: int = 300
    retrieval_ms: int = 200
    reranking_ms: int = 400
    generation_ttft_ms: int = 1000
    output_guardrail_ms: int = 150
    total_ms: int = 2000


@dataclass(frozen=True)
class RetrievalConfig:
    top_k_dense: int = 20
    top_k_sparse: int = 20
    fusion_alpha: float = 0.75  # weight on dense score, Weaviate's default
    rerank_top_n: int = 5
    mmr_lambda: float = 0.5  # 1.0 = pure relevance, 0.0 = pure diversity
    autocut_jumps: int = 1
    rewrite_confidence_threshold: float = 0.55  # below this, rewrite the query
    max_context_chunks: int = 5  # EKRAG: accuracy plateaus/reverses past ~5-10


@dataclass(frozen=True)
class ChunkingConfig:
    target_chunk_chars: int = 900
    max_chunk_chars: int = 1500
    chunk_overlap_sentences: int = 1
    add_context_prefix: bool = True  # Anthropic-style contextual retrieval


@dataclass(frozen=True)
class Settings:
    encoder_backend: str = os.getenv("RAG_ENCODER_BACKEND", "tfidf")  # tfidf | sentence-transformers | openai
    generator_backend: str = os.getenv("RAG_GENERATOR_BACKEND", "template")  # template | anthropic | openai
    reranker_backend: str = os.getenv("RAG_RERANKER_BACKEND", "lexical")  # lexical | cross-encoder

    anthropic_api_key: str | None = os.getenv("ANTHROPIC_API_KEY")
    openai_api_key: str | None = os.getenv("OPENAI_API_KEY")
    anthropic_model: str = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    embedding_dim: int = int(os.getenv("RAG_EMBEDDING_DIM", "256"))

    latency: LatencyBudget = field(default_factory=LatencyBudget)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)

    cache_similarity_threshold: float = 0.97
    cache_max_entries: int = 512
    cache_ttl_seconds: int = 3600


SETTINGS = Settings()
