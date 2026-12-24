"""Repeatable, authorization-aware retrieval benchmark."""

import json
import os
import sys

from app.core.config import get_settings
from app.embeddings.factory import create_embedding_runtime
from app.evaluation.metrics import evaluate_retrieval
from app.retrieval.chroma_store import ChromaVectorStore
from app.retrieval.local_reranker import get_local_reranker
from app.security.authorization import UserPrincipal

BENCHMARK_CASES = [
    {
        "name": "operating_hours",
        "query": "What are the operating hours of the Knowledge Operations desk?",
        "expected": ["c77f23da6911e003420e78a2f2de8d196e7da55e83f790557354013db6d394a0"],
        "answerable": True,
    },
    {
        "name": "pdf_processing_target",
        "query": "What is the initial processing target for a PDF with fewer than 20 pages?",
        "expected": [
            "1838991fce3269e3c630bdaf916bd31d3e0e2919d494397e908a33f101befded",
            "dae11291f08f9a73c1d74b4223823c2b36b10fb09fd1071079f064b8176b0621",
        ],
        "answerable": True,
    },
    {
        "name": "ready_status",
        "query": "When is a document considered Ready?",
        "expected": ["1838991fce3269e3c630bdaf916bd31d3e0e2919d494397e908a33f101befded"],
        "answerable": True,
    },
    {
        "name": "pending_escalation",
        "query": "When should a Pending document be escalated?",
        "expected": [
            "1838991fce3269e3c630bdaf916bd31d3e0e2919d494397e908a33f101befded",
            "dae11291f08f9a73c1d74b4223823c2b36b10fb09fd1071079f064b8176b0621",
        ],
        "answerable": True,
    },
    {
        "name": "unknown_ceo",
        "query": "Who is the company's CEO?",
        "expected": [],
        "answerable": False,
    },
]


def main() -> int:
    user_id = os.getenv("EVIDEN_EVAL_USER_ID", "").strip()
    if not user_id:
        print(
            "ERROR: Set EVIDEN_EVAL_USER_ID to the authenticated document "
            "owner identity before running this benchmark.",
            file=sys.stderr,
        )
        return 2

    settings = get_settings()
    embeddings, vector_settings = create_embedding_runtime(settings)

    reranker = None
    if settings.local_reranker_enabled:
        reranker = get_local_reranker(
            settings.local_reranker_model_repo,
            settings.local_reranker_max_length,
            settings.local_reranker_batch_size,
        )

    store = ChromaVectorStore(
        embedding_provider=embeddings,
        settings=vector_settings,
        reranker=reranker,
    )

    if store.count() == 0:
        print("ERROR: The configured Chroma collection is empty.", file=sys.stderr)
        return 2

    principal = UserPrincipal(user_id=user_id)
    unauthorized_principal = UserPrincipal(user_id=f"{user_id}:unauthorized-eval")
    top_k = min(settings.retrieval_top_k, 20)

    unauthorized_chunks = store.search(
        BENCHMARK_CASES[0]["query"],
        unauthorized_principal,
        top_k=top_k,
    )
    authorization_isolation_passed = len(unauthorized_chunks) == 0

    print(
        f"{'PASS' if authorization_isolation_passed else 'FAIL'} | "
        f"authorization_isolation | "
        f"unauthorized_retrieved={len(unauthorized_chunks)}"
    )

    results = []
    answerable_metrics = []
    unanswerable_false_positives = 0

    print("EVIDEN RETRIEVAL BENCHMARK")
    print(f"Collection: {vector_settings.chroma_collection_name}")
    print(f"Stored chunks: {store.count()}")
    print(f"Reranker enabled: {reranker is not None}")
    print(f"Top K: {top_k}")
    print(f"Cases: {len(BENCHMARK_CASES)}")

    for case in BENCHMARK_CASES:
        chunks = store.search(
            case["query"],
            principal,
            top_k=top_k,
        )

        retrieved_ids = [
            chunk.metadata.get("chunk_id")
            for chunk in chunks
            if isinstance(chunk.metadata.get("chunk_id"), str)
        ]

        metrics = evaluate_retrieval(
            case["expected"],
            retrieved_ids,
            k=top_k,
        )

        if case["answerable"]:
            answerable_metrics.append(metrics)
            passed = metrics["recall_at_k"] == 1.0
        else:
            passed = len(retrieved_ids) == 0
            if not passed:
                unanswerable_false_positives += 1

        result = {
            "name": case["name"],
            "answerable": case["answerable"],
            "passed": passed,
            "retrieved_count": len(retrieved_ids),
            "metrics": metrics,
        }
        results.append(result)

        print(
            f"{'PASS' if passed else 'FAIL'} | {case['name']} | "
            f"retrieved={len(retrieved_ids)} | "
            f"recall@{top_k}={metrics['recall_at_k']} | "
            f"mrr={metrics['mrr']:.4f} | "
            f"ndcg@{top_k}={metrics['ndcg_at_k']:.4f}"
        )

    count = len(answerable_metrics)
    summary = {
        "total_cases": len(results),
        "passed_cases": sum(item["passed"] for item in results),
        "failed_cases": sum(not item["passed"] for item in results),
        "answerable_cases": count,
        "mean_recall_at_k": (
            sum(item["recall_at_k"] for item in answerable_metrics) / count if count else None
        ),
        "mean_precision_at_k": (
            sum(item["precision_at_k"] for item in answerable_metrics) / count if count else None
        ),
        "mean_mrr": (sum(item["mrr"] for item in answerable_metrics) / count if count else None),
        "mean_ndcg_at_k": (
            sum(item["ndcg_at_k"] for item in answerable_metrics) / count if count else None
        ),
        "unanswerable_false_positives": unanswerable_false_positives,
        "authorization_isolation_passed": authorization_isolation_passed,
        "unauthorized_retrieved_count": len(unauthorized_chunks),
    }

    print("\nSUMMARY")
    print(json.dumps(summary, indent=2))

    return 0 if summary["failed_cases"] == 0 and authorization_isolation_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
