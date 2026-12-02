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


def _flag(name: str, default: bool) -> bool:
    """Boolean env var: unset -> `default`; "1/true/yes" -> True; anything else -> False."""
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes")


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
    vector_backend: str = os.getenv("RAG_VECTOR_BACKEND", "memory")  # memory | pgvector

    # --- environment / safety switches -------------------------------------
    # "production" turns off every convenience that is unsafe on a real
    # deployment (demo keys endpoint, demo seeding) unless explicitly re-enabled.
    env: str = os.getenv("RAG_ENV", "development")  # development | production
    enable_demo_keys: bool = _flag("RAG_ENABLE_DEMO_KEYS", default=os.getenv("RAG_ENV", "development") != "production")
    seed_demo_data: bool = _flag("RAG_SEED_DEMO", default=os.getenv("RAG_ENV", "development") != "production")
    rate_limit_per_minute: int = int(os.getenv("RAG_RATE_LIMIT_PER_MINUTE", "120"))  # 0 disables

    # --- Postgres / pgvector -----------------------------------------------
    database_url: str | None = os.getenv("DATABASE_URL")
    pg_pool_min: int = int(os.getenv("RAG_PG_POOL_MIN", "1"))
    pg_pool_max: int = int(os.getenv("RAG_PG_POOL_MAX", "10"))
    hnsw_m: int = int(os.getenv("RAG_HNSW_M", "16"))
    hnsw_ef_construction: int = int(os.getenv("RAG_HNSW_EF_CONSTRUCTION", "64"))
    hnsw_ef_search: int = int(os.getenv("RAG_HNSW_EF_SEARCH", "100"))

    # --- sentence-transformers encoder -------------------------------------
    st_model_name: str = os.getenv("RAG_ST_MODEL_NAME", "BAAI/bge-small-en-v1.5")
    st_batch_size: int = int(os.getenv("RAG_ST_BATCH_SIZE", "32"))
    # None = auto-detect from the model name (BGE/E5/Nomic); "" = explicitly no prefix.
    st_query_prefix: str | None = os.getenv("RAG_ST_QUERY_PREFIX")
    st_document_prefix: str | None = os.getenv("RAG_ST_DOCUMENT_PREFIX")
    st_device: str | None = os.getenv("RAG_ST_DEVICE") or None  # None = let torch pick
    st_truncate_dim: int | None = int(os.environ["RAG_ST_TRUNCATE_DIM"]) if os.getenv("RAG_ST_TRUNCATE_DIM") else None

    # --- cross-encoder reranker --------------------------------------------
    cross_encoder_model: str = os.getenv("RAG_CROSS_ENCODER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    cross_encoder_batch_size: int = int(os.getenv("RAG_CROSS_ENCODER_BATCH_SIZE", "16"))
    cross_encoder_max_candidates: int = int(os.getenv("RAG_CROSS_ENCODER_MAX_CANDIDATES", "20"))
    cross_encoder_blend: float = float(os.getenv("RAG_CROSS_ENCODER_BLEND", "0.0"))
    cross_encoder_max_length: int = int(os.getenv("RAG_CROSS_ENCODER_MAX_LENGTH", "384"))

    anthropic_api_key: str | None = os.getenv("ANTHROPIC_API_KEY")
    openai_api_key: str | None = os.getenv("OPENAI_API_KEY")
    anthropic_model: str = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    llm_timeout_seconds: float = float(os.getenv("RAG_LLM_TIMEOUT_SECONDS", "30"))
    llm_max_retries: int = int(os.getenv("RAG_LLM_MAX_RETRIES", "2"))

    embedding_dim: int = int(os.getenv("RAG_EMBEDDING_DIM", "256"))

    latency: LatencyBudget = field(default_factory=LatencyBudget)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)

    cache_similarity_threshold: float = 0.97
    cache_max_entries: int = 512
    cache_ttl_seconds: int = 3600


SETTINGS = Settings()
