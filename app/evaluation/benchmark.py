"""Document-independent, authorization-aware retrieval benchmark."""

import json
import os
import sys
from pathlib import Path

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.embeddings.factory import create_embedding_runtime
from app.evaluation.metrics import evaluate_retrieval
from app.retrieval.chroma_store import ChromaVectorStore
from app.retrieval.local_reranker import get_local_reranker
from app.security.authorization import UserPrincipal


def normalize_text(value: str) -> str:
    """Normalize whitespace and case for evidence matching."""
    return " ".join(value.split()).casefold()


def load_cases(dataset_path: Path) -> list[dict]:
    """Load and validate an independent benchmark dataset."""
    try:
        dataset = json.loads(dataset_path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Unable to load benchmark dataset: {exc}") from exc

    if not isinstance(dataset, dict) or dataset.get("version") != 1:
        raise ValueError("Benchmark dataset must have version 1.")

    cases = dataset.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("Benchmark dataset must contain at least one case.")

    seen_ids = set()

    for case in cases:
        if not isinstance(case, dict):
            raise ValueError("Every benchmark case must be an object.")

        case_id = case.get("id")
        query = case.get("query")
        answerable = case.get("answerable")

        if not isinstance(case_id, str) or not case_id.strip() or case_id in seen_ids:
            raise ValueError("Every case must have a unique, non-empty id.")

        if not isinstance(query, str) or not query.strip():
            raise ValueError(f"Case {case_id}: query must not be empty.")

        if not isinstance(answerable, bool):
            raise ValueError(f"Case {case_id}: answerable must be boolean.")

        seen_ids.add(case_id)

        if answerable:
            if not isinstance(case.get("source"), str) or not case["source"].strip():
                raise ValueError(f"Case {case_id}: source is required.")

            if not isinstance(case.get("evidence"), str) or not case["evidence"].strip():
                raise ValueError(f"Case {case_id}: evidence is required.")
        elif case.get("source") is not None or case.get("evidence") is not None:
            raise ValueError(
                f"Case {case_id}: unanswerable cases must have null source and evidence."
            )

    return cases


def resolve_evidence(store, principal, case: dict, authorized_documents: list[dict]) -> list[str]:
    """Resolve independently supplied evidence to one authorized chunk ID."""
    matching_documents = [
        document for document in authorized_documents if document["source"] == case["source"]
    ]

    if len(matching_documents) != 1:
        raise ValueError(
            f"Case {case['id']}: source {case['source']!r} matched "
            f"{len(matching_documents)} authorized documents; expected exactly one."
        )

    document_id = matching_documents[0]["document_id"]
    expected_evidence = normalize_text(case["evidence"])

    records = store.collection.get(
        where={"document_id": {"$eq": document_id}},
        include=["documents", "metadatas"],
    )

    expected_matches = []

    for chunk_id, content, metadata in zip(
        records.get("ids") or [],
        records.get("documents") or [],
        records.get("metadatas") or [],
        strict=True,
    ):
        if not isinstance(metadata, dict):
            continue

        if not isinstance(chunk_id, str) or not isinstance(content, str):
            continue

        if metadata.get("document_id") != document_id:
            continue

        from app.security.authorization import authorize_document

        if not authorize_document(metadata, principal).allowed:
            continue

        normalized_content = normalize_text(content)
        if expected_evidence in normalized_content:
            stored_chunk_id = metadata.get("chunk_id")
            if isinstance(stored_chunk_id, str) and stored_chunk_id == chunk_id:
                expected_matches.append((len(normalized_content), stored_chunk_id))

    if not expected_matches:
        raise ValueError(
            f"Case {case['id']}: supplied evidence was not found in "
            f"authorized chunks of {case['source']!r}."
        )

    return [min(expected_matches)[1]]


def evaluate_benchmark_case(
    answerable: bool,
    expected_ids: list[str],
    retrieved_ids: list[str],
    top_k: int,
) -> dict:
    """Score answerable retrieval cases; report unanswerable retrieval separately."""
    if not answerable:
        return {"passed": None, "metrics": None}

    metrics = evaluate_retrieval(expected_ids, retrieved_ids, k=top_k)
    return {
        "passed": metrics["recall_at_k"] == 1.0,
        "metrics": metrics,
    }


def main() -> int:
    user_id = os.getenv("RAG_EVAL_USER_ID", "").strip()
    if not user_id:
        print("ERROR: Set RAG_EVAL_USER_ID to the authenticated document owner.", file=sys.stderr)
        return 2

    dataset_path = Path(os.getenv("RAG_EVAL_DATASET", "evaluation/benchmark_cases.json"))

    try:
        cases = load_cases(dataset_path)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    settings = get_settings()
    configure_logging(settings.log_level)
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
    authorized_documents = store.list_documents(principal)

    if not authorized_documents:
        print("ERROR: No authorized documents are available for evaluation.", file=sys.stderr)
        return 2

    try:
        resolved_cases = []
        for case in cases:
            expected_ids = (
                resolve_evidence(store, principal, case, authorized_documents)
                if case["answerable"]
                else []
            )
            resolved_cases.append((case, expected_ids))
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    top_k = min(settings.retrieval_top_k, 20)

    # Test isolation against every protected document with a matching benchmark case.
    protected_documents = [
        document for document in authorized_documents
        if document["classification"] != "public"
    ]

    unauthorized_principal = UserPrincipal(user_id=f"{user_id}:unauthorized-eval")
    unauthorized_retrieved_count = 0
    authorization_tested_count = 0
    authorization_untested_count = 0

    for target in protected_documents:
        target_case = next(
            (
                case
                for case, _ in resolved_cases
                if case["answerable"] and case["source"] == target["source"]
            ),
            None,
        )

        if target_case is None:
            authorization_untested_count += 1
            continue

        unauthorized_chunks = store.search(
            target_case["query"],
            unauthorized_principal,
            top_k=top_k,
        )

        leaked_count = sum(
            chunk.metadata.get("document_id") == target["document_id"]
            for chunk in unauthorized_chunks
        )

        unauthorized_retrieved_count += leaked_count
        authorization_tested_count += 1

    if unauthorized_retrieved_count > 0:
        authorization_isolation_status = "FAIL"
    elif authorization_tested_count == 0:
        authorization_isolation_status = "NOT_TESTED"
    elif authorization_untested_count > 0:
        authorization_isolation_status = "PARTIAL"
    else:
        authorization_isolation_status = "PASS"

    print(
        f"{authorization_isolation_status} | authorization_isolation | "
        f"tested={authorization_tested_count} | "
        f"untested={authorization_untested_count} | "
        f"protected_document_leaks={unauthorized_retrieved_count}"
    )

    results = []
    answerable_metrics = []
    unanswerable_cases = 0
    unanswerable_with_retrieval = 0

    print("\nRETRIEVAL BENCHMARK")
    print(f"Dataset: {dataset_path}")
    print(f"Collection: {vector_settings.chroma_collection_name}")
    print(f"Stored chunks: {store.count()}")
    print(f"Authorized documents: {len(authorized_documents)}")
    print(f"Reranker enabled: {reranker is not None}")
    print(f"Top K: {top_k}")
    print(f"Cases: {len(resolved_cases)}")

    for case, expected_ids in resolved_cases:
        chunks = store.search(case["query"], principal, top_k=top_k)

        retrieved_ids = [
            chunk.metadata.get("chunk_id")
            for chunk in chunks
            if isinstance(chunk.metadata.get("chunk_id"), str)
        ]

        evaluation = evaluate_benchmark_case(case["answerable"], expected_ids, retrieved_ids, top_k)
        metrics = evaluation["metrics"]
        passed = evaluation["passed"]

        if case["answerable"]:
            answerable_metrics.append(metrics)
            print(
                f"{'PASS' if passed else 'FAIL'} | {case['id']} | "
                f"retrieved={len(retrieved_ids)} | "
                f"recall@{top_k}={metrics['recall_at_k']} | "
                f"mrr={metrics['mrr']:.4f} | "
                f"ndcg@{top_k}={metrics['ndcg_at_k']:.4f}"
            )
        else:
            unanswerable_cases += 1
            if retrieved_ids:
                unanswerable_with_retrieval += 1
            print(
                f"DIAGNOSTIC | {case['id']} | "
                f"retrieved={len(retrieved_ids)} | "
                "answerability_not_evaluated"
            )

        results.append(
            {
                "id": case["id"],
                "answerable": case["answerable"],
                "passed": passed,
                "retrieved_count": len(retrieved_ids),
                "metrics": metrics,
            }
        )

    count = len(answerable_metrics)
    summary = {
        "total_cases": len(results),
        "passed_cases": sum(item["passed"] is True for item in results),
        "failed_cases": sum(item["passed"] is False for item in results),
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
        "evaluated_cases": count,
        "unanswerable_cases": unanswerable_cases,
        "unanswerable_with_retrieval": unanswerable_with_retrieval,
        "unanswerable_retrieval_rate": (
            unanswerable_with_retrieval / unanswerable_cases if unanswerable_cases else None
        ),
        "authorization_isolation_status": authorization_isolation_status,
        "authorization_documents_tested": authorization_tested_count,
        "authorization_documents_untested": authorization_untested_count,
        "unauthorized_retrieved_count": unauthorized_retrieved_count,
    }

    print("\nSUMMARY")
    print(json.dumps(summary, indent=2))

    return 0 if (
        summary["failed_cases"] == 0
        and authorization_isolation_status == "PASS"
    ) else 1


if __name__ == "__main__":
    raise SystemExit(main())
