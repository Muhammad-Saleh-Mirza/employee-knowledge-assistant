# Employee Knowledge Assistant

Ask questions about internal company documents (HR policy, security policy, engineering
runbooks, product FAQs) and get cited answers that never cross company boundaries. The sample
data is synthetic, for two fictional companies, Acme and Globex.

A working, tested, end-to-end implementation of an **enterprise-grade Retrieval-Augmented
Generation architecture**: authentication, input/output guardrails, query rewriting, hybrid
(dense + sparse) retrieval, reranking, grounded generation, multi-tenant access control,
GDPR compliance, and trace-level observability with an evaluation harness that diagnoses
*why* an answer failed, not just that it did.

It follows the architecture described in Splunk's ["How to Architect an Enterprise RAG
System"](https://www.splunk.com/en_us/blog/artificial-intelligence/enterprise-rag-system.html)
(Pratik Bhavsar, Sept 2026) stage by stage. Every module's docstring cites the specific
finding from that article it implements, so the code doubles as an annotated walkthrough of
the architecture, not just an implementation of it.

**Runs completely offline, with no API key, in under a second per query** — the default
encoder, reranker and generator are all dependency-light local implementations — while every
component is a swappable interface so flipping in Claude/OpenAI generation, a real sentence-
transformer encoder, or Postgres/pgvector storage is a one-line config change, not a
rewrite.

```
git clone <this-repo> && cd employee-knowledge-assistant
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn enterprise_rag.api.main:app --reload
# → http://localhost:8000/docs
```

## Why this project

RAG systems are easy to demo and hard to run in production — the Splunk article's framing is
that most production failures trace back to retrieval and chunking, not the LLM, and that
production readiness is mostly about things a tutorial-level RAG demo skips entirely: access
control, latency budgets, abstention, multi-tenancy, and diagnosing *which pipeline stage*
produced a bad answer. This project builds all of that, not just the retrieve-then-generate
happy path:

- **Auth-scoped, tenant-isolated retrieval** — not a demo flag, an enforced pre-filter, with a
  regression test that would fail if it ever leaked (`tests/test_tenant_isolation.py`).
- **A grounding/abstention gate** — the system says "I don't know" instead of confidently
  answering from irrelevant context (this is failure point FP1 from the article's taxonomy,
  made preventable rather than just diagnosable after the fact).
- **Explicit per-stage latency budgets**, checked live against real timings, not aspirational
  numbers in a doc.
- **An evaluation harness that classifies *why* a wrong answer is wrong** — against the seven
  RAG failure points from Barnett et al., the taxonomy the article opens with — rather than
  just reporting an accuracy percentage.
- **GDPR erasure that actually cascades** across every store that holds a copy of the data
  (vector index, sparse index, object store, cache, history), with a test that verifies it.

## Architecture

```mermaid
flowchart LR
    Q[Query] --> AUTH[Auth<br/>identity → tenant filter]
    AUTH --> IG[Input guardrail<br/>PII / injection / toxicity]
    IG -->|blocked| BLOCK[Blocked response]
    IG --> RW[Query rewriter<br/>confidence-gated + decomposition]
    RW --> CACHE{Semantic cache<br/>tenant-scoped}
    CACHE -->|hit| RESP[Response]
    CACHE -->|miss| RET[Hybrid retrieval<br/>dense + BM25, fan-out]
    RET --> RR[Reranker]
    RR --> GATE{Grounding gate<br/>Chunk Relevance}
    GATE -->|nothing relevant| ABSTAIN[Abstain: 'not found']
    GATE -->|relevant| GEN[Generator<br/>template / Claude / OpenAI]
    GEN --> OG[Output guardrail<br/>adherence / competitor / brand]
    OG --> RESP
    RESP -.async, off critical path.-> EVAL[Evaluators + tracing]
```

Each stage is its own module; see `enterprise_rag/pipeline.py` for the orchestration and the
per-stage latency budget checks.

| Stage | Module | Article section it implements |
|---|---|---|
| Auth → tenant filter | `auth.py`, `types.Identity` | "User authentication" |
| Input guardrail | `guardrails/input_guardrail.py` | "Input guardrail" (PoisonedRAG, Llama Guard) |
| Query rewriter | `rewriter.py` | "Query rewriter" (confidence-gated router) |
| Encoder | `encoders/` | "Encoder" (MTEB, Matryoshka truncation) |
| Chunking | `ingestion/chunking.py` | "Document ingestion and chunking" (paragraph grouping, contextual retrieval) |
| Indexer / storage | `store/` | "Indexer and data storage" |
| Vector store | `store/vector_store.py` | "Vector database" (HNSW/DiskANN notes, ACORN filtering) |
| Hybrid search | `retrieval/hybrid.py` | "Hybrid search" (relativeScoreFusion, α=0.75) |
| MMR / autocut / sentence-window | `retrieval/mmr.py`, `autocut.py`, chunking's parent-window | "Techniques for improving retrieval" |
| Reranker | `retrieval/reranker.py` | "Reranker" (latency budget breakdown by reranker type) |
| Generator | `generation/` | "Generator" (vLLM/SGLang, TTFT/TPOT, pricing) |
| Latency budgets | `config.py`, `pipeline.py` | "Latency budgets and parallelization" |
| Output guardrail | `guardrails/output_guardrail.py` | "Output guardrail and user feedback" |
| Observability | `observability/` | "Observability" (Chunk Relevance, Context Adherence, span types) |
| Caching | `cache.py` | "Caching" |
| Multi-tenancy / GDPR | `compliance.py` | "Rollback, multi-tenancy, and compliance" |

## Quickstart

```bash
pip install -r requirements.txt
uvicorn enterprise_rag.api.main:app --reload
```

The app seeds two demo tenants (`acme`, `globex`) from `data/corpus/` on startup and serves
their API keys at `GET /v1/demo-keys`. That is a convenience for the demo only: with
`RAG_ENV=production` the endpoint returns 404 and demo seeding is off (see
[Production deployment](#production-deployment)).

```bash
KEY=$(curl -s localhost:8000/v1/demo-keys | python3 -c "import json,sys;print(json.load(sys.stdin)['acme'])")

curl -s -X POST localhost:8000/v1/query \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"query": "How many days of PTO do employees get?"}' | python3 -m json.tool
```

```json
{
  "answer": "Full-time Acme employees accrue 20 days of paid time off (PTO) per calendar year...",
  "citations": [{"chunk_id": "...", "doc_id": "...", "source_path": ".../acme/hr_policy.md", "score": 0.67}],
  "guardrail_blocked": false,
  "total_latency_ms": 6.1,
  "stage_timings": [{"name": "retrieval", "duration_ms": 3.5, "budget_ms": 200, "over_budget": false}, ...]
}
```

Ask the *same* question authenticated as `globex` instead and you get Globex's numbers, from
Globex's documents only — that's the tenant-scoped metadata filter, not two separate demos.

Other endpoints: `POST /v1/query/stream` (token streaming), `POST /v1/feedback`,
`DELETE /v1/gdpr/user/{id}` (Article 17 erasure), `GET /v1/gdpr/user/{id}/export` (Article 20),
`GET /v1/trace/{trace_id}` (span inspection) - all authenticated; the GDPR endpoints allow a
user to act on their own data and a tenant `admin` on any user *in their own tenant* (never
across tenants). Operational endpoints: `GET /health` (liveness), `GET /ready` (readiness,
checks the database), `GET /metrics` (Prometheus). Full interactive docs at `/docs`.

### Docker

```bash
# Zero-dependency demo (in-memory index, offline backends) -> http://localhost:8000
docker compose up --build

# Production-shaped stack: Postgres + pgvector, sentence-transformers, cross-encoder -> http://localhost:8001
docker compose --profile pgvector up --build
```

The second profile starts `pgvector/pgvector:pg16` plus an API image built with
`INSTALL_ML=1` (CPU-only torch + sentence-transformers). The first start downloads model
weights into the `hf-cache` volume. See [Production deployment](#production-deployment).

## Configuration — swap any backend with one env var

Every model-shaped component is behind an interface (`encoders/base.py`, `generation/base.py`,
`retrieval/reranker.py`) with a factory (`get_encoder`, `get_generator`, `get_reranker`) that
reads a single env var. Defaults run fully offline; see `.env.example`.

| Component | Default (offline) | Production option | Env var |
|---|---|---|---|
| Encoder | TF-IDF + truncated SVD | `sentence-transformers` (default model `BAAI/bge-small-en-v1.5`) or OpenAI `text-embedding-3-large` | `RAG_ENCODER_BACKEND` |
| Generator | Extractive template (never hallucinates, can't synthesize) | Claude Sonnet 5 or GPT-4o | `RAG_GENERATOR_BACKEND` |
| Reranker | Lexical cross-scorer | `cross-encoder/ms-marco-MiniLM-L-6-v2` | `RAG_RERANKER_BACKEND` |
| Vector + sparse store | In-memory exact cosine + BM25 | Postgres + pgvector (HNSW) + full-text search | `RAG_VECTOR_BACKEND`, `DATABASE_URL` |

Other knobs (all in `config.py`, all env-driven): `RAG_ST_MODEL_NAME`, `RAG_ST_BATCH_SIZE`,
`RAG_ST_DEVICE`, `RAG_ST_TRUNCATE_DIM`, `RAG_CROSS_ENCODER_MODEL`,
`RAG_CROSS_ENCODER_MAX_CANDIDATES`, `RAG_CROSS_ENCODER_BLEND`, `RAG_HNSW_EF_SEARCH`,
`RAG_RATE_LIMIT_PER_MINUTE`, `RAG_LLM_TIMEOUT_SECONDS`, `RAG_ENV`.

**What is and isn't verified for the neural backends.** The encoder and reranker code is
exercised against the *real* sentence-transformers library in CI using tiny, randomly
initialised models built on the fly (`tests/tiny_models.py`): that proves loading, batching,
pooling, prefixes, truncation, score ranges and candidate caps work, with no downloads. It
says nothing about retrieval *quality*. The pretrained models themselves (BGE, MS MARCO
MiniLM) were not downloadable in the environment this was developed in, so the lexical-vs-
cross-encoder and TF-IDF-vs-BGE comparisons have **not been run yet**. To produce them:

```bash
pip install -r requirements-ml.txt
python -m enterprise_rag.eval.run_eval \
  --matrix "tfidf:lexical,sentence-transformers:lexical,sentence-transformers:cross-encoder"
# -> reports/comparison.md (hit@1, MRR, nDCG@5, answer accuracy, latency per configuration)
```

### Encoder and reranker details

- **Asymmetric encoding.** BGE / E5 / Nomic models are trained with an instruction on the
  query side. `BaseEncoder` has separate `encode_query` / `encode_documents` entry points; the
  pipeline uses the right one at each point (`tests/test_encoder_and_reranker.py` asserts
  ingestion never uses the query path and vice versa), and prefixes are auto-detected per
  model family or overridden via env.
- **Cross-encoder reranking** scores only the top `max_candidates` first-stage results (bounds
  latency), returns sigmoid-normalised 0-1 relevance, and can blend the first-stage score back
  in (`RAG_CROSS_ENCODER_BLEND`). Both models run in worker threads (`asyncio.to_thread`) behind
  a lock, so one slow request cannot stall the event loop.

## Production deployment

`RAG_VECTOR_BACKEND=pgvector` moves everything durable into one Postgres database
(`store/pg.py`): chunks + embeddings (pgvector **HNSW**, cosine), the sparse side of hybrid
search (Postgres **full-text search**, `ts_rank_cd`, in the same table), GDPR ownership
records, and hashed API keys. State survives restarts and several API replicas can share it.

```bash
export RAG_ENV=production RAG_VECTOR_BACKEND=pgvector RAG_ENCODER_BACKEND=sentence-transformers \
       RAG_RERANKER_BACKEND=cross-encoder DATABASE_URL=postgresql://user:pass@host:5432/rag
python -m enterprise_rag.admin init-db
KEY=$(python -m enterprise_rag.admin create-key --tenant acme --user alice --roles admin)
python -m enterprise_rag.admin ingest --tenant acme --user alice --path ./handbook --category hr
uvicorn enterprise_rag.api.main:app --host 0.0.0.0 --port 8000
```

Design points:

- **Tenant isolation is a SQL `WHERE`**, so another tenant's rows are never scored, plus a
  second Python check on whatever comes back. `tests/test_pgvector.py` asserts it at the store
  level and end to end.
- **Filtered ANN is lossy, and handled.** HNSW returns its `ef_search` nearest candidates and
  *then* the filter removes rows, so a selective filter can return fewer than `top_k` even
  when more matches exist. The store enables pgvector's iterative scans when available (>= 0.8)
  and otherwise, if a result is short while the tenant verifiably has more rows, re-runs the
  query as an exact scan (`exact_fallbacks` counts how often). Tested deterministically by
  simulating a lossy index result.
- **Encoder/table consistency.** Changing the embedding model means re-embedding. The store
  refuses to start against a table built for a different vector size, and refuses a
  corpus-fitted encoder (TF-IDF) with persistent storage, since its vector space changes on
  every restart.
- **GDPR that survives restarts.** Ownership is stored per (tenant, user) in Postgres; erasure
  is tenant-scoped, idempotent, and retry-safe (ownership is forgotten only after every store
  was cleaned).
- **Security defaults.** GDPR/trace/feedback endpoints require auth; demo keys and demo data are
  off in production; API keys are stored as SHA-256 hashes and are revocable; secrets are never
  logged; per-identity rate limiting returns `429` + `Retry-After`; the container runs as a
  non-root user.
- **Resilience.** LLM calls have explicit timeouts and bounded retries; if the generator still
  fails, the response degrades to the extractive generator over the same retrieved context
  (`"degraded": true`, `rag_generation_fallback_total`) instead of a 500. Blocking work (encoder,
  reranker, LLM) runs off the event loop.
- **Observability.** `/metrics` exposes request outcomes (answered / abstained / blocked /
  cached), per-stage latency histograms and over-budget counters with low-cardinality labels;
  every response carries `X-Request-ID` and each request writes one structured access-log line.

## Latency budgets

`config.py`'s `LatencyBudget` declares a budget per stage; `pipeline.py` checks real timings
against it live and logs a structured warning the moment a stage runs over, rather than
discovering it later in aggregated logs:

| Stage | Budget | Blocking? |
|---|---|---|
| Input guardrail | 100ms | Yes |
| Query rewrite | 300ms | Yes (gated on confidence — most queries skip it) |
| Retrieval | 200ms | Yes (dense + sparse fan out concurrently) |
| Reranking | 400ms | Yes |
| Generation (TTFT) | 1000ms | Yes, to first token |
| Output guardrail | 150ms | Blocking rails only |
| Evaluation & logging | — | **No** — off the critical path (`asyncio.create_task`) |

On the demo corpus, the offline backends finish the whole pipeline in **~3-9ms**, orders of
magnitude under budget — the budget machinery is what matters here, not the number, since a
real deployment with an API-backed generator will spend most of its time in the ~1s TTFT
stage instead.

## Evaluation

```bash
python -m enterprise_rag.eval.run_eval
```

Runs every query in `eval/gold_set.py` through the full pipeline and reports retrieval quality
(Hit@K, MRR@10, nDCG@5) and generation quality separately, plus the five Splunk Agent
Observability-style trace metrics (Chunk Relevance, Context Relevance, Context Precision,
Context Adherence, Completeness — see `observability/evaluators.py`), writing both a JSON and
a Markdown report to `reports/`.

Current results on the 14-query gold set (12 answerable + 2 deliberately hard: one genuinely
out-of-corpus question that should be refused, one multi-aspect question that needs
decomposition):

| Metric | Score |
|---|---|
| Hit@1 / Hit@3 / Hit@5 | 0.929 |
| MRR@10 | 0.929 |
| nDCG@5 | 0.929 |
| Answer accuracy | **1.0** |
| Context Adherence | 0.787 |
| Completeness | 0.690 |

The one retrieval "miss" is by design: the out-of-corpus query correctly has no relevant
document to retrieve, so it scores 0 on Hit@K while still scoring **correct** on generation
(the system abstains instead of hallucinating — see the grounding gate below). That's the
point of scoring retrieval and generation separately, per the article's framing.

### The grounding gate: FP1 made preventable

The article's failure-point taxonomy opens with FP1: *"Documents can't answer the question;
the system answers anyway."* Early in building this, that's exactly what happened — a query
about a benefit the corpus doesn't mention got a confident, fluent, completely fabricated
answer stitched from irrelevant chunks. `pipeline.py`'s grounding gate fixes this structurally:
Chunk Relevance is scored *before* generation, not just diagnosed after, and if nothing in the
reranked set survives, the system abstains and skips the generation call entirely — cheaper
*and* honest. `tests/test_pipeline.py::test_pipeline_abstains_on_out_of_corpus_query` and the
`refusal` category in the eval report cover this.

## Testing

```bash
pytest -v        # 120 tests: 97 run anywhere; 18 more need Postgres, 5 more need torch (see below)
TEST_DATABASE_URL=postgresql://rag:rag@localhost:5433/rag pytest -v   # after: docker compose --profile pgvector up -d db
pytest tests/test_encoder_and_reranker.py   # real-library tests need requirements-ml.txt (else skipped)
```

Coverage spans chunking, encoders, hybrid retrieval/MMR/autocut, guardrails, rewriter, cache
tenant-scoping, tenant isolation, GDPR cascade, the full pipeline (including LLM-failure
degradation), the FastAPI surface (auth, authorization, rate limits, readiness, metrics),
eval-metric correctness, and the Postgres backend (store, full-text search, SQL-injection
resistance, restart persistence, idempotent seeding, GDPR across restarts, admin CLI).

CI (`.github/workflows/ci.yml`) runs the suite on Python 3.11/3.12 against a real
`pgvector/pgvector:pg16` service container, runs the eval harness and uploads its report, runs
the encoder/reranker tests against the real sentence-transformers library in a separate job,
validates both compose profiles, and builds the Docker image.

Several of these tests are regression tests for real bugs found while building this, kept as
tests rather than fixed silently:
- `tests/test_cache.py::test_cache_is_scoped_per_tenant` — the semantic cache was originally
  keyed on query text alone, so an identical question from a different tenant served the
  first tenant's cached answer. A second copy of an answer is still subject to access control.
- `tests/test_eval_metrics.py::test_ndcg_is_bounded_zero_to_one` — an early version of the
  eval harness scored nDCG@5 above 1.0 because citations are per-*chunk* while nDCG is defined
  over unique *documents*; several chunks from one relevant document inflated DCG past its own
  IDCG. Fixed by deduping to per-document rank before scoring (`eval/run_eval.py`).
- `tests/test_api.py::test_gdpr_erase_requires_authentication` - the erasure endpoint used to be
  callable by anyone, with no credentials (and an earlier test encoded that). It now requires
  auth and tenant-scoped authorization.

## Known limitations (and what production would still need)

Being upfront about these is the point, not a footnote:

- **Neural model quality is unmeasured.** The default encoder (TF-IDF+SVD) and reranker (lexical
  overlap) are honest offline baselines. The sentence-transformers / cross-encoder backends are
  verified for *mechanics* (see above) but the pretrained models were never downloaded in the
  development environment, so no retrieval-quality numbers exist for them yet. Run the
  `--matrix` comparison before quoting any.
- **The gold set is small (14 queries over a small two-tenant corpus).** Fine for regression
  testing and for comparing configurations; not statistically meaningful as a quality claim.
- **Postgres full-text search is not BM25.** The pgvector backend ranks the sparse side with
  `ts_rank_cd`; the in-memory backend uses BM25. On the 14-query gold set the two backends score
  identically (with an offline hashing encoder), but that is parity on a toy corpus, not proof
  they rank the same on yours.
- **Verified against pgvector 0.6.0 / Postgres 16 only.** The `pgvector/pgvector:pg16` image
  ships a newer pgvector (iterative-scan path), which is implemented but could not be run in
  the development environment. The Dockerfile and the `pgvector` compose profile were validated
  for syntax (`docker compose config`) but **no image was built or run there** (no Docker
  daemon); CI builds the default image.
- **Rate limiting is per process.** With N replicas the effective limit is N x the setting. Use a
  gateway or Redis-backed limiter for a strict global limit.
- **Still local/in-memory in places:** the conversation history (SQLite) and document object
  store (local files) are single-node; the semantic cache is per process. A multi-replica
  deployment should move these to Postgres/S3/Redis behind the same interfaces.
- **Auth is API keys.** Hashed, revocable, role-aware, but no OIDC/JWT, key expiry or rotation
  workflow, and `/metrics` should be exposed on an internal network only.
- **GDPR here is mechanics, not legal compliance.** Erasure cascades across the stores this
  project owns; it has no audit log, retention policy, consent management, or backups handling.
- **Ingestion handles markdown only.** `load_with_docling` is a documented stub for PDF/Office
  parsing (layout, tables, OCR).
- **The grounding-gate and rewrite-confidence heuristics are lexical, not learned**
  (`LLMJudge` in `observability/evaluators.py` is the extension point), and the input guardrail
  is regex/keyword based (`LlamaGuardInputGuardrail` is a stubbed integration point).
- **`/v1/query/stream` duplicates a slice of `pipeline.py`'s logic** (retrieval fan-out +
  grounding gate) because streaming has to start emitting before `RagPipeline.answer` would
  return. Next step: restructure `RagPipeline` around an async generator both endpoints consume.

## Project structure

```
enterprise_rag/
  api/            FastAPI app, schemas, rate limiter, Prometheus metrics
  encoders/       Pluggable dense encoders (tfidf/sentence-transformers/openai)
  generation/     Pluggable generators (template/anthropic/openai)
  guardrails/     Input + output guardrails
  ingestion/      Loading, paragraph chunking, ingestion pipeline
  observability/  Tracing spans + RAG quality evaluators
  retrieval/      Hybrid search, MMR, autocut, reranker, router, retriever
  store/          Store interfaces, in-memory stores, Postgres/pgvector stores (pg.py), object + history stores
  eval/           Gold set, metrics, evaluation harness
  admin.py        Ops CLI: init-db, create/revoke API keys, idempotent ingest
  auth.py         API-key authentication → Identity
  cache.py        Tenant-scoped semantic cache
  compliance.py   Multi-tenancy + GDPR erasure/export
  config.py       All tunables, including latency budgets
  pipeline.py     End-to-end orchestration
  rewriter.py     Confidence-gated query rewriting + decomposition
  bootstrap.py    Wires every component into one running System
data/corpus/      Sample two-tenant enterprise knowledge base (HR/security/eng/product docs)
tests/            120 tests across every module + full-stack and Postgres integration
reports/          Generated by the eval harness (gitignored)
```

## What this demonstrates

Built to be read closely, not just run: every non-obvious design decision has a comment
explaining the tradeoff and, where relevant, the specific benchmark number from the source
article that motivated it — the kind of reasoning a system-design interview or a code review
actually probes for. Talking points if you're using this as a portfolio piece:

- Designed and implemented a 15-stage enterprise RAG pipeline (auth → guardrails → hybrid
  retrieval → reranking → grounded generation → observability) with per-stage latency budgets
  enforced at runtime.
- Built a tenant-isolated, multi-tenant retrieval layer with a regression-tested access-control
  boundary and cascading GDPR erasure across five independent stores.
- Implemented a grounding/abstention gate that prevents a specific documented RAG failure mode
  (confidently answering from irrelevant context) rather than only detecting it after the fact.
- Built an evaluation harness classifying failures against a published seven-point RAG failure
  taxonomy, with retrieval and generation quality scored independently on the same trace.
- Found and fixed two non-obvious bugs in the system's own tooling (a cross-tenant cache leak,
  an out-of-bounds eval metric) through targeted testing, and kept both as permanent regression
  tests.

## License

MIT — see `LICENSE`.
