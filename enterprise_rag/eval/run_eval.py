"""Evaluation harness.

Runs every gold-set query through the full pipeline (not just the
retriever in isolation) and reports two independent scorecards, exactly
as the article frames it: retrieval quality and generation quality,
scored separately on the same trace. Where an answer misses its
expected substrings, the failure is classified against the seven RAG
failure points (Barnett et al.) so a wrong answer comes with a triage
label instead of just a red X — "read that ranking as a triage order:
if your first instinct when an answer is wrong is to rewrite the system
prompt, you are starting at the stage where errors are least likely to
originate."

Usage: `python -m enterprise_rag.eval.run_eval`
"""
from __future__ import annotations

import asyncio
import json
import statistics
import tempfile
from pathlib import Path

from ..bootstrap import System, build_system, seed_demo_tenants
from ..observability.evaluators import EvaluatorSuite
from ..types import FailurePoint
from .gold_set import GOLD_SET, GoldItem
from .metrics import hit_at_k, ndcg_at_k, reciprocal_rank

REPORT_DIR = Path(__file__).resolve().parent.parent.parent / "reports"


def _dedupe_preserve_order(doc_ids: list[str]) -> list[str]:
    """Citations are per-CHUNK, and several retrieved chunks routinely come
    from the same document (that's the point of returning several chunks).
    Standard hit@k/MRR/nDCG are defined over a ranked list of unique
    documents, so scoring the raw per-chunk doc_id list directly would let
    one relevant document occupying ranks 1-3 inflate nDCG past 1.0 (each
    occurrence counted as a fresh relevance hit). Rank is by each
    document's first, best-scoring appearance.
    """
    seen: list[str] = []
    for doc_id in doc_ids:
        if doc_id not in seen:
            seen.append(doc_id)
    return seen


def _classify_failure(item: GoldItem, retrieved_doc_ids: list[str], relevant_doc_ids: set[str], answer: str) -> FailurePoint:
    if not any(d in relevant_doc_ids for d in retrieved_doc_ids):
        return FailurePoint.FP2_MISSED_TOP_RANKED if retrieved_doc_ids else FailurePoint.FP1_MISSING_CONTENT
    answer_lower = answer.lower()
    if not any(sub.lower() in answer_lower for sub in item.reference_answer_contains):
        return FailurePoint.FP4_NOT_EXTRACTED
    return FailurePoint.NONE


async def run() -> dict:
    # Evaluate against a throwaway index. The default on-disk index persists
    # between runs, so reusing it would pile up duplicate copies of every
    # document under fresh random ids and make the filename -> doc_id scoring
    # below pick stale ids, making results drift run to run.
    with tempfile.TemporaryDirectory(prefix="enterprise_rag_eval_") as index_dir:
        system = build_system(index_dir=Path(index_dir))
        try:
            return await _evaluate(system)
        finally:
            system.history_store.close()  # Windows can't delete an open SQLite file


async def _evaluate(system: System) -> dict:
    api_keys = seed_demo_tenants(system)

    # doc filename -> doc_id, scoped per tenant, for gold-set scoring
    filename_to_doc_id: dict[tuple[str, str], str] = {}
    for doc_id in system.object_store.all_ids():
        doc = system.object_store.get(doc_id)
        if doc is not None:
            filename_to_doc_id[(doc.tenant_id, doc.metadata.get("filename", ""))] = doc_id

    evaluator_suite = EvaluatorSuite()

    retrieval_rows, generation_rows, trace_evals = [], [], []

    for item in GOLD_SET:
        identity = system.authenticator.authenticate(api_keys[item.tenant_id])
        relevant_doc_ids = {
            filename_to_doc_id[(item.tenant_id, fn)]
            for fn in item.relevant_doc_filenames
            if (item.tenant_id, fn) in filename_to_doc_id
        }

        response = await system.pipeline.answer(item.query, identity, use_cache=False)
        ranked_doc_ids = _dedupe_preserve_order([c["doc_id"] for c in response.citations])

        h1 = hit_at_k(ranked_doc_ids, relevant_doc_ids, k=1)
        h3 = hit_at_k(ranked_doc_ids, relevant_doc_ids, k=3)
        h5 = hit_at_k(ranked_doc_ids, relevant_doc_ids, k=5)
        mrr = reciprocal_rank(ranked_doc_ids, relevant_doc_ids, k=10)
        ndcg5 = ndcg_at_k(ranked_doc_ids, relevant_doc_ids, k=5)
        retrieval_rows.append(
            {"query": item.query, "tenant": item.tenant_id, "hit@1": h1, "hit@3": h3, "hit@5": h5, "mrr@10": mrr, "ndcg@5": ndcg5}
        )

        answer_correct = any(sub.lower() in response.answer.lower() for sub in item.reference_answer_contains)
        failure_point = FailurePoint.NONE if answer_correct else _classify_failure(item, ranked_doc_ids, relevant_doc_ids, response.answer)
        generation_rows.append(
            {
                "query": item.query,
                "tenant": item.tenant_id,
                "category": item.category,
                "answer_correct": answer_correct,
                "failure_point": failure_point.value,
                "answer": response.answer,
                "latency_ms": round(response.total_latency_ms, 2),
            }
        )

        trace_eval = evaluator_suite.run(
            item.query, response.retrieved_chunks, response.answer,
            extra_stopwords=frozenset({item.tenant_id.lower()}),
        )
        trace_evals.append(trace_eval.as_dict())

    def _avg(rows: list[dict], key: str) -> float:
        return round(statistics.fmean(r[key] for r in rows), 3) if rows else 0.0

    summary = {
        "num_queries": len(GOLD_SET),
        "retrieval": {
            "hit@1": _avg(retrieval_rows, "hit@1"),
            "hit@3": _avg(retrieval_rows, "hit@3"),
            "hit@5": _avg(retrieval_rows, "hit@5"),
            "mrr@10": _avg(retrieval_rows, "mrr@10"),
            "ndcg@5": _avg(retrieval_rows, "ndcg@5"),
        },
        "generation": {
            "answer_accuracy": round(sum(r["answer_correct"] for r in generation_rows) / len(generation_rows), 3),
            "avg_latency_ms": round(statistics.fmean(r["latency_ms"] for r in generation_rows), 2),
            "failure_point_breakdown": {
                fp.value: sum(1 for r in generation_rows if r["failure_point"] == fp.value) for fp in FailurePoint
            },
        },
        "trace_quality": {
            "context_relevance": round(statistics.fmean(t["context_relevance"] for t in trace_evals), 3),
            "context_precision": round(statistics.fmean(t["context_precision"] for t in trace_evals), 3),
            "context_adherence": round(statistics.fmean(t["context_adherence"] for t in trace_evals), 3),
            "completeness": round(statistics.fmean(t["completeness"] for t in trace_evals), 3),
        },
    }

    return {
        "summary": summary,
        "retrieval_rows": retrieval_rows,
        "generation_rows": generation_rows,
    }


def _write_reports(result: dict) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "eval_report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    summary = result["summary"]
    lines = [
        "# Evaluation Report",
        "",
        f"Queries evaluated: {summary['num_queries']}",
        "",
        "## Retrieval quality",
        "",
        "| Metric | Score |",
        "|---|---|",
        *[f"| {k} | {v} |" for k, v in summary["retrieval"].items()],
        "",
        "## Generation quality",
        "",
        f"- Answer accuracy: **{summary['generation']['answer_accuracy']}**",
        f"- Avg end-to-end latency: **{summary['generation']['avg_latency_ms']} ms**",
        "",
        "### Failure point breakdown",
        "",
        "| Failure point | Count |",
        "|---|---|",
        *[f"| {k} | {v} |" for k, v in summary["generation"]["failure_point_breakdown"].items() if v > 0 or k == "none"],
        "",
        "## Trace quality (Splunk Agent Observability-style evaluators)",
        "",
        "| Metric | Score |",
        "|---|---|",
        *[f"| {k} | {v} |" for k, v in summary["trace_quality"].items()],
        "",
        "## Per-query results",
        "",
        "| Query | Tenant | Correct | Failure point | Latency (ms) |",
        "|---|---|---|---|---|",
        *[
            f"| {r['query']} | {r['tenant']} | {'✅' if r['answer_correct'] else '❌'} | {r['failure_point']} | {r['latency_ms']} |"
            for r in result["generation_rows"]
        ],
    ]
    (REPORT_DIR / "eval_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    result = asyncio.run(run())
    _write_reports(result)
    print(json.dumps(result["summary"], indent=2))
    print(f"\nFull report written to {REPORT_DIR / 'eval_report.md'}")


if __name__ == "__main__":
    main()
