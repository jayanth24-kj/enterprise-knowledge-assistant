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
    document_id: str | None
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
    document_id: str | None = None,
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
        tool_input: dict[str, Any] = {
            "query": state["query"],
            "fields": [field.model_dump() for field in state["fields"]],
            "top_k": state["top_k"],
        }
        if state.get("document_id") is not None:
            tool_input["document_id"] = state["document_id"]
        result = extraction_tool.invoke(tool_input)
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
            "document_id": document_id,
        }
    )["result"]
