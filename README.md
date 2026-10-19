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
transformer encoder, or a production vector database is a one-line config change, not a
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

The app seeds two demo tenants (`acme`, `globex`) from `data/corpus/` on startup and prints/
serves their API keys at `GET /v1/demo-keys` (a convenience for this demo only — never do
this in a real deployment).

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

Other endpoints: `POST /v1/query/stream` (SSE-style token streaming), `POST /v1/feedback`,
`DELETE /v1/gdpr/user/{id}` (Article 17 erasure), `GET /v1/gdpr/user/{id}/export` (Article 20),
`GET /v1/trace/{trace_id}` (span inspection). Full interactive docs at `/docs`.

### Docker

```bash
docker build -t employee-knowledge-assistant . && docker run -p 8000:8000 employee-knowledge-assistant
```

## Configuration — swap any backend with one env var

Every model-shaped component is behind an interface (`encoders/base.py`, `generation/base.py`,
`retrieval/reranker.py`) with a factory (`get_encoder`, `get_generator`, `get_reranker`) that
reads a single env var. Defaults run fully offline; see `.env.example`.

| Component | Default (offline) | Production option | Env var |
|---|---|---|---|
| Encoder | TF-IDF + truncated SVD | `sentence-transformers` or OpenAI `text-embedding-3-large` | `RAG_ENCODER_BACKEND` |
| Generator | Extractive template (never hallucinates, can't synthesize) | Claude Sonnet 5 or GPT-4o | `RAG_GENERATOR_BACKEND` |
| Reranker | Lexical cross-scorer | `cross-encoder/ms-marco-MiniLM-L-6-v2` | `RAG_RERANKER_BACKEND` |

The `sentence-transformers` and cross-encoder backends aren't exercised by the tests in this
repo because model downloads from huggingface.co weren't reachable in the sandbox this was
built in — but the code is real and ready; `pip install sentence-transformers` and flip the
env var.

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
pytest -v            # 58 tests: chunking, encoders, hybrid retrieval/MMR/autocut, guardrails,
                      # rewriter, cache tenant-scoping, tenant isolation, GDPR cascade,
                      # full pipeline, FastAPI integration, eval metric correctness
```

CI (`.github/workflows/ci.yml`) runs the suite on Python 3.11/3.12, runs the eval harness and
uploads its report as a build artifact, and builds the Docker image.

Two of these tests are regression tests for real bugs found while building this, kept as
tests rather than fixed silently:
- `tests/test_cache.py::test_cache_is_scoped_per_tenant` — the semantic cache was originally
  keyed on query text alone, so an identical question from a different tenant served the
  first tenant's cached answer. A second copy of an answer is still subject to access control.
- `tests/test_eval_metrics.py::test_ndcg_is_bounded_zero_to_one` — an early version of the
  eval harness scored nDCG@5 above 1.0 because citations are per-*chunk* while nDCG is defined
  over unique *documents*; several chunks from one relevant document inflated DCG past its own
  IDCG. Fixed by deduping to per-document rank before scoring (`eval/run_eval.py`).

## Known limitations (and what production would need)

Being upfront about these is the point, not a footnote — a system that claims to have no
tradeoffs hasn't actually grappled with the hard parts:

- **The default encoder (TF-IDF+SVD) and reranker (lexical overlap) are not semantically
  strong.** They're honest, dependency-light baselines chosen so the whole pipeline runs
  offline and deterministically. Swap `RAG_ENCODER_BACKEND=sentence-transformers` and
  `RAG_RERANKER_BACKEND=cross-encoder` for real semantic quality — the interfaces are already
  there (see `encoders/sentence_transformer_encoder.py`, `retrieval/reranker.py`).
- **The vector store is exact brute-force search**, not HNSW/DiskANN. Correct and fast enough
  for a demo corpus; wouldn't scale past maybe tens of thousands of chunks. `store/vector_store.py`
  documents the production alternative and the pre-filter-vs-ACORN tradeoff it sidesteps.
- **The grounding-gate and rewrite-confidence heuristics are lexical, not learned.** They're
  tuned and tested against this corpus (see the extensive commentary in
  `observability/evaluators.py` about the false positives that came from naive stopword
  filtering) but a real deployment should compare against an LLM-judge or a trained classifier
  (`LLMJudge` in `observability/evaluators.py` is the extension point).
- **`/v1/query/stream` duplicates a slice of `pipeline.py`'s logic** (retrieval fan-out +
  grounding gate) instead of sharing it, because streaming has to start emitting before
  `RagPipeline.answer` would return. Next step would be restructuring `RagPipeline` around an
  async generator both endpoints consume.
- **BM25 rebuilds the whole sparse index on every ingest** (`retrieval/sparse_index.py`) —
  fine at this scale, not for high-frequency incremental ingestion; a real deployment would use
  Elasticsearch/OpenSearch for the sparse side.
- **No real hosted guardrail model.** `guardrails/input_guardrail.py` is regex/keyword-based;
  `LlamaGuardInputGuardrail` is a stubbed integration point for Llama Guard 4 / Prompt Guard 2.

## Project structure

```
enterprise_rag/
  api/            FastAPI app, request/response schemas
  encoders/       Pluggable dense encoders (tfidf/sentence-transformers/openai)
  generation/     Pluggable generators (template/anthropic/openai)
  guardrails/     Input + output guardrails
  ingestion/      Loading, paragraph chunking, ingestion pipeline
  observability/  Tracing spans + RAG quality evaluators
  retrieval/      Hybrid search, MMR, autocut, reranker, router, retriever
  store/          Vector store, sparse index, object store, history store
  eval/           Gold set, metrics, evaluation harness
  auth.py         API-key authentication → Identity
  cache.py        Tenant-scoped semantic cache
  compliance.py   Multi-tenancy + GDPR erasure/export
  config.py       All tunables, including latency budgets
  pipeline.py     End-to-end orchestration
  rewriter.py     Confidence-gated query rewriting + decomposition
  bootstrap.py    Wires every component into one running System
data/corpus/      Sample two-tenant enterprise knowledge base (HR/security/eng/product docs)
tests/            58 tests across every module + full-stack integration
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
