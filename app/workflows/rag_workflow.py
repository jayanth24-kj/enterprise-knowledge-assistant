"""LangGraph workflow for secure, evidence-grounded RAG answering."""

from collections.abc import Callable
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from app.core.text_normalization import is_exhaustive_query
from app.retrieval.chroma_store import RetrievedChunk
from app.services.rag_service import INSUFFICIENT_EVIDENCE_MARKER
from app.tools.langchain_tools import create_document_tools


class RAGWorkflowState(TypedDict, total=False):
    """State passed between the RAG workflow nodes."""

    query: str
    principal: Any
    top_k: int
    document_id: str | None
    chunks: list[RetrievedChunk]
    status: str
    answer: str
    sources: list[dict]


def execute_rag_workflow(
    query: str,
    principal: Any,
    top_k: int,
    retrieval_service: Any,
    settings: Any,
    model_factory: Callable,
    answer_generator: Callable,
    *,
    document_id: str | None = None,
) -> dict:
    """Run an isolated, authorization-aware RAG workflow."""

    tools = create_document_tools(principal, retrieval_service)
    search_tool = tools["search_authorized_documents"]

    def validate_query(state: RAGWorkflowState) -> dict:
        normalized = state["query"].strip()

        if not normalized:
            raise ValueError("Question must not be empty.")

        if state.get("principal") is None:
            raise ValueError("An authenticated principal is required.")

        return {"query": normalized}

    def retrieve_authorized_documents(state: RAGWorkflowState) -> dict:
        scoped_doc_id = state.get("document_id")
        tool_input: dict[str, Any] = {
            "query": state["query"],
            "top_k": state["top_k"],
        }
        if scoped_doc_id is not None:
            tool_input["document_id"] = scoped_doc_id

        chunks = search_tool.invoke(tool_input)
        if (
            not chunks
            and scoped_doc_id is not None
            and callable(getattr(retrieval_service, "get_authorized_document_chunks", None))
        ):
            # For an explicitly selected compact authorized document (e.g., a
            # 1-3 page resume or memo), pass its authorized chunks directly so
            # document-level questions can be answered while the LLM still
            # abstains on unsupported questions.
            chunks = retrieval_service.get_authorized_document_chunks(
                scoped_doc_id,
                state["principal"],
            )
        elif (
            chunks
            and is_exhaustive_query(state["query"])
            and callable(getattr(retrieval_service, "expand_authorized_neighbors", None))
        ):
            chunks = retrieval_service.expand_authorized_neighbors(
                state["query"],
                chunks,
                state["principal"],
            )
        return {"chunks": chunks}

    def route_on_evidence(state: RAGWorkflowState) -> str:
        return "answer" if state.get("chunks") else "abstain"

    def prepare_grounded_answer(state: RAGWorkflowState) -> dict:
        model = model_factory(settings)
        answer, sources = answer_generator(
            state["query"],
            state["chunks"],
            model,
        )

        if answer.strip() == INSUFFICIENT_EVIDENCE_MARKER:
            return {
                "status": "insufficient_evidence",
                "answer": (
                    "I couldn't find sufficiently relevant information "
                    "in the documents you are authorized to access."
                ),
                "sources": [],
            }

        return {
            "status": "answered",
            "answer": answer,
            "sources": sources,
        }

    def abstain_without_evidence(state: RAGWorkflowState) -> dict:
        return {
            "status": "insufficient_evidence",
            "answer": (
                "I couldn't find sufficiently relevant information "
                "in the documents you are authorized to access."
            ),
            "sources": [],
        }

    graph = StateGraph(RAGWorkflowState)

    graph.add_node("validate_query", validate_query)
    graph.add_node("retrieve_authorized_documents", retrieve_authorized_documents)
    graph.add_node("prepare_grounded_answer", prepare_grounded_answer)
    graph.add_node("abstain_without_evidence", abstain_without_evidence)

    graph.add_edge(START, "validate_query")
    graph.add_edge("validate_query", "retrieve_authorized_documents")

    graph.add_conditional_edges(
        "retrieve_authorized_documents",
        route_on_evidence,
        {
            "answer": "prepare_grounded_answer",
            "abstain": "abstain_without_evidence",
        },
    )

    graph.add_edge("prepare_grounded_answer", END)
    graph.add_edge("abstain_without_evidence", END)

    workflow = graph.compile()

    return workflow.invoke(
        {
            "query": query,
            "principal": principal,
            "top_k": top_k,
            "document_id": document_id,
        }
    )
