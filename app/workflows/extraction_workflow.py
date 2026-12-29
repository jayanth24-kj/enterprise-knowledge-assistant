"""LangGraph workflow for authorized deterministic structured extraction."""

from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from app.schemas.extraction import ExtractionField
from app.tools.langchain_tools import create_document_tools


class ExtractionWorkflowState(TypedDict, total=False):
    query: str
    fields: list[ExtractionField]
    principal: Any
    top_k: int
    result: dict


def execute_extraction_workflow(
    query: str,
    fields: list[ExtractionField],
    principal: Any,
    retrieval_service: Any,
    top_k: int = 5,
    *,
    settings: Any = None,
    allow_external_processing: bool = False,
) -> dict:
    """Execute structured extraction through the shared authorized tool."""

    tools = create_document_tools(
        principal,
        retrieval_service,
        settings=settings,
        allow_external_processing=allow_external_processing,
    )
    extraction_tool = tools["extract_structured_fields"]

    def validate_request(state: ExtractionWorkflowState) -> dict:
        normalized = state["query"].strip()

        if not normalized:
            raise ValueError("Extraction query must not be empty.")

        if state.get("principal") is None:
            raise ValueError("An authenticated principal is required.")

        if not state.get("fields"):
            raise ValueError("At least one extraction field is required.")

        if not 1 <= state["top_k"] <= 20:
            raise ValueError("top_k must be between 1 and 20.")

        return {"query": normalized}

    def extract_fields(state: ExtractionWorkflowState) -> dict:
        result = extraction_tool.invoke(
            {
                "query": state["query"],
                "fields": [field.model_dump() for field in state["fields"]],
                "top_k": state["top_k"],
            }
        )
        return {"result": result}

    graph = StateGraph(ExtractionWorkflowState)
    graph.add_node("validate_request", validate_request)
    graph.add_node("extract_fields", extract_fields)
    graph.add_edge(START, "validate_request")
    graph.add_edge("validate_request", "extract_fields")
    graph.add_edge("extract_fields", END)

    return graph.compile().invoke(
        {
            "query": query,
            "fields": fields,
            "principal": principal,
            "top_k": top_k,
        }
    )["result"]
