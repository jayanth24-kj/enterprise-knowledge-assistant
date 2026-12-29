"""End-to-end grounded-answer and abstention benchmark."""

import json
import os
import re
import sys
from pathlib import Path

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.embeddings.factory import create_embedding_runtime
from app.evaluation.benchmark import load_cases
from app.llm.provider import build_chat_model
from app.retrieval.chroma_store import ChromaVectorStore
from app.retrieval.local_reranker import get_local_reranker
from app.security.authorization import UserPrincipal
from app.workflows.document_workflow import execute_document_workflow

CITATION_PATTERN = re.compile(r"\[(S\d+)\]")


def evaluate_answer(case: dict, result: dict) -> dict:
    """Evaluate answer status, citation integrity, and source consistency."""

    status = result.get("status")
    answer = result.get("answer", "")
    sources = result.get("sources", [])

    if not isinstance(answer, str) or not isinstance(sources, list):
        return {"passed": False, "reason": "invalid_response"}

    if not case["answerable"]:
        passed = status == "insufficient_evidence" and not sources
        return {
            "passed": passed,
            "reason": "correct_abstention" if passed else "expected_abstention",
        }

    if status != "answered":
        return {"passed": False, "reason": "unexpected_abstention"}

    if not sources:
        return {"passed": False, "reason": "missing_sources"}

    source_ids = {
        source.get("source_id")
        for source in sources
        if isinstance(source, dict)
    }

    citations = CITATION_PATTERN.findall(answer)

    if not citations:
        return {"passed": False, "reason": "missing_citations"}

    if not set(citations).issubset(source_ids):
        return {"passed": False, "reason": "invalid_citation"}

    cited_sources = [
        source
        for source in sources
        if source.get("source_id") in citations
    ]

    if not any(source.get("source") == case["source"] for source in cited_sources):
        return {"passed": False, "reason": "expected_source_not_cited"}

    return {
        "passed": True,
        "reason": "grounded_answer_contract_passed",
    }


def main() -> int:
    user_id = os.getenv("RAG_EVAL_USER_ID", "").strip()

    if not user_id:
        print("ERROR: Set RAG_EVAL_USER_ID.", file=sys.stderr)
        return 2

    dataset_path = Path(
        os.getenv("RAG_EVAL_DATASET", "evaluation/benchmark_cases.json")
    )

    try:
        cases = load_cases(dataset_path)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    settings = get_settings()

    if not settings.llm_external_data_enabled:
        print(
            "ERROR: Enable LLM_EXTERNAL_DATA_ENABLED after approving "
            "external transmission of retrieved document excerpts.",
            file=sys.stderr,
        )
        return 2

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
        print("ERROR: Chroma collection is empty.", file=sys.stderr)
        return 2

    principal = UserPrincipal(user_id=user_id)

    if not store.list_documents(principal):
        print("ERROR: No authorized documents found.", file=sys.stderr)
        return 2

    top_k = min(settings.retrieval_top_k, 20)

    print("\nGROUNDED ANSWER AND ABSTENTION BENCHMARK")
    print(f"Dataset: {dataset_path}")
    print(f"Collection: {vector_settings.chroma_collection_name}")
    print(f"Top K: {top_k}")
    print(f"Cases: {len(cases)}")
    print("LLM calls: enabled")

    results = []

    for case in cases:
        try:
            workflow_result = execute_document_workflow(
                mode="ask",
                query=case["query"],
                principal=principal,
                retrieval_service=store,
                top_k=top_k,
                settings=settings,
                model_factory=build_chat_model,
                answer_generator=__import__(
                    "app.services.rag_service",
                    fromlist=["generate_grounded_answer"],
                ).generate_grounded_answer,
            )

            evaluation = evaluate_answer(case, workflow_result)

        except Exception as exc:
            evaluation = {
                "passed": False,
                "reason": f"workflow_error:{type(exc).__name__}",
            }

        result = {
            "id": case["id"],
            "answerable": case["answerable"],
            **evaluation,
        }

        results.append(result)

        print(
            f"{'PASS' if evaluation['passed'] else 'FAIL'} | "
            f"{case['id']} | {evaluation['reason']}"
        )

    answerable = [item for item in results if item["answerable"] is True]
    unanswerable = [item for item in results if item["answerable"] is False]

    summary = {
        "total_cases": len(results),
        "passed_cases": sum(item["passed"] for item in results),
        "failed_cases": sum(not item["passed"] for item in results),
        "answerable_cases": len(answerable),
        "grounded_answer_contract_passes": sum(
            item["passed"] for item in answerable
        ),
        "unanswerable_cases": len(unanswerable),
        "correct_abstentions": sum(
            item["passed"] for item in unanswerable
        ),
        "abstention_rate": (
            sum(item["passed"] for item in unanswerable) / len(unanswerable)
            if unanswerable else None
        ),
        "results": results,
    }

    print("\nSUMMARY")
    print(json.dumps(summary, indent=2))

    return 0 if summary["failed_cases"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
