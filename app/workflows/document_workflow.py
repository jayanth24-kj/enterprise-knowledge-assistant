"""Unified LangGraph entry point for document Q&A and extraction."""

from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from app.schemas.extraction import ExtractionField
from app.workflows.extraction_workflow import execute_extraction_workflow
from app.workflows.rag_workflow import execute_rag_workflow


class DocumentWorkflowState(TypedDict, total=False):
    """Shared state for document Q&A and structured extraction."""

    mode: Literal["ask", "extract"]
    query: str
    principal: Any
    retrieval_service: Any
    top_k: int
    document_id: str | None
    fields: list[ExtractionField] | None
    settings: Any
    model_factory: Any
    answer_generator: Any
    result: dict
    allow_external_processing: bool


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
    allow_external_processing: bool = False,
    document_id: str | None = None,
) -> dict:
    """Route an authorized document operation through a parent LangGraph."""

    def validate_request(state: DocumentWorkflowState) -> dict:
        if state["mode"] not in ("ask", "extract"):
            raise ValueError("mode must be 'ask' or 'extract'.")

        normalized = state["query"].strip() if isinstance(
            state.get("query"), str
        ) else ""

        if not normalized:
            raise ValueError("Query must not be empty.")

        if state.get("principal") is None:
            raise ValueError("An authenticated principal is required.")

        value = state.get("top_k")
        if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 20:
            raise ValueError("top_k must be between 1 and 20.")

        if state["mode"] == "extract":
            if not state.get("fields"):
                raise ValueError("At least one extraction field is required.")
        else:
            if (
                state.get("settings") is None
                or state.get("model_factory") is None
                or state.get("answer_generator") is None
            ):
                raise ValueError("RAG dependencies are required for ask mode.")

            if state.get("fields") is not None:
                raise ValueError("Extraction fields are only valid in extract mode.")

        return {"query": normalized}

    def route_by_mode(state: DocumentWorkflowState) -> str:
        return state["mode"]

    def run_extraction(state: DocumentWorkflowState) -> dict:
        result = execute_extraction_workflow(
            query=state["query"],
            fields=state["fields"],
            principal=state["principal"],
            retrieval_service=state["retrieval_service"],
            top_k=state["top_k"],
            settings=state.get("settings"),
            allow_external_processing=state.get("allow_external_processing", False),
            document_id=state.get("document_id"),
        )
        return {"result": result}

    def run_rag(state: DocumentWorkflowState) -> dict:
        result = execute_rag_workflow(
            query=state["query"],
            principal=state["principal"],
            top_k=state["top_k"],
            retrieval_service=state["retrieval_service"],
            settings=state["settings"],
            model_factory=state["model_factory"],
            answer_generator=state["answer_generator"],
            document_id=state.get("document_id"),
        )
        return {"result": result}

    graph = StateGraph(DocumentWorkflowState)

    graph.add_node("validate_request", validate_request)
    graph.add_node("run_extraction", run_extraction)
    graph.add_node("run_rag", run_rag)

    graph.add_edge(START, "validate_request")
    graph.add_conditional_edges(
        "validate_request",
        route_by_mode,
        {
            "extract": "run_extraction",
            "ask": "run_rag",
        },
    )
    graph.add_edge("run_extraction", END)
    graph.add_edge("run_rag", END)

    workflow = graph.compile()

    result = workflow.invoke(
        {
            "mode": mode,
            "query": query,
            "principal": principal,
            "retrieval_service": retrieval_service,
            "top_k": top_k,
            "document_id": document_id,
            "fields": fields,
            "settings": settings,
            "model_factory": model_factory,
            "answer_generator": answer_generator,
            "allow_external_processing": allow_external_processing,
        }
    )

    return result["result"]
