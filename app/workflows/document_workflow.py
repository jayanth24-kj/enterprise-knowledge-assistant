"""Unified LangGraph entry point for document Q&A and extraction."""

from typing import Any, Literal

from app.schemas.extraction import ExtractionField
from app.workflows.extraction_workflow import execute_extraction_workflow
from app.workflows.rag_workflow import execute_rag_workflow


def execute_document_workflow(
    mode: Literal["ask", "extract"],
    query: str,
    principal: Any,
    retrieval_service: Any,
    top_k: int = 5,
    *,
    fields: list[ExtractionField] | None = None,
    settings: Any = None,
    model_factory: Any = None,
    answer_generator: Any = None,
) -> dict:
    """Dispatch an authorized document operation to its LangGraph workflow."""

    if mode not in ("ask", "extract"):
        raise ValueError("mode must be 'ask' or 'extract'.")

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must not be empty.")

    if principal is None:
        raise ValueError("An authenticated principal is required.")

    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 20:
        raise ValueError("top_k must be between 1 and 20.")

    if mode == "extract":
        if not fields:
            raise ValueError("At least one extraction field is required.")

        return execute_extraction_workflow(
            query=query,
            fields=fields,
            principal=principal,
            retrieval_service=retrieval_service,
            top_k=top_k,
        )

    if settings is None or model_factory is None or answer_generator is None:
        raise ValueError("RAG dependencies are required for ask mode.")

    if fields is not None:
        raise ValueError("Extraction fields are only valid in extract mode.")

    return execute_rag_workflow(
        query=query,
        principal=principal,
        top_k=top_k,
        retrieval_service=retrieval_service,
        settings=settings,
        model_factory=model_factory,
        answer_generator=answer_generator,
    )
