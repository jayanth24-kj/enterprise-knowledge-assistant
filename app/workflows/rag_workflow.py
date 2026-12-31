"""LangGraph workflow for secure, evidence-grounded RAG answering."""

import re
from collections.abc import Callable
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from app.core.text_normalization import (
    INSTRUCTION_STOPWORDS,
    content_stems,
    extract_identifiers,
    extract_orphaned_trailing_heading,
    heading_matches_query,
    is_exhaustive_query,
    requests_section_commentary,
    requests_subsection_inventory,
)
from app.retrieval.chroma_store import (
    RetrievedChunk,
    SectionInventoryResult,
    _has_identifier_heading,
)
from app.services.rag_service import INSUFFICIENT_EVIDENCE_MARKER
from app.tools.langchain_tools import create_document_tools

_BROAD_SCOPED_PATTERNS = (
    re.compile(
        r"\b(?:summari[sz]e|summary|overview|key\s+points?|highlights?|outline|"
        r"qualifications?|background)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:list|describe|explain|outline|give|provide|show|include|tell|extract|"
        r"what\s+are|what\s+is)\b.+\b(?:and|&)\b",
        re.IGNORECASE,
    ),
)


def _is_broad_scoped_query(query: str) -> bool:
    """Return True when a query requests a broad or multi-section document view."""
    if not isinstance(query, str) or not query.strip():
        return False
    return is_exhaustive_query(query) or any(
        pattern.search(query) for pattern in _BROAD_SCOPED_PATTERNS
    )


def _has_matching_identifier_anchor(query: str, chunks: list[RetrievedChunk]) -> bool:
    """Return True when the top chunk has a standalone heading matching query IDs."""
    identifiers = extract_identifiers(query)
    if not identifiers or not chunks:
        return False
    top_content = getattr(chunks[0], "content", "")
    if not isinstance(top_content, str) or not top_content.strip():
        return False
    query_stems = set(content_stems(query, extra_stopwords=INSTRUCTION_STOPWORDS))
    return _has_identifier_heading(top_content, identifiers, query_stems)


def _has_orphaned_heading_candidate(query: str, chunks: list[RetrievedChunk]) -> bool:
    """Return True when any retrieved chunk ends with a heading matching the query."""
    for chunk in chunks:
        heading = extract_orphaned_trailing_heading(getattr(chunk, "content", ""))
        if heading and heading_matches_query(heading, query):
            return True
    return False


class RAGWorkflowState(TypedDict, total=False):
    """State passed between the RAG workflow nodes."""

    query: str
    principal: Any
    top_k: int
    document_id: str | None
    chunks: list[RetrievedChunk]
    context_note: str | None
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
        can_load_compact = (
            scoped_doc_id is not None
            and callable(getattr(retrieval_service, "get_authorized_document_chunks", None))
        )
        context_note: str | None = None
        if can_load_compact and (
            not chunks
            or (_is_broad_scoped_query(state["query"]) and len(chunks) < state["top_k"])
        ):
            # For an explicitly selected compact authorized document (<= 10
            # chunks), load its complete authorized chunks when retrieval is
            # empty or returns partial hits for a broad, multi-section question.
            # Long documents return [] here, preserving the retrieved hits.
            compact_chunks = retrieval_service.get_authorized_document_chunks(
                scoped_doc_id,
                state["principal"],
            )
            if compact_chunks:
                chunks = compact_chunks
        elif chunks:
            if requests_subsection_inventory(state["query"]):
                status_collector = getattr(
                    retrieval_service,
                    "collect_section_subsection_inventory_with_status",
                    None,
                )
                plain_collector = getattr(
                    retrieval_service,
                    "collect_section_subsection_inventory",
                    None,
                )
                inv_result = None
                if callable(status_collector):
                    candidate = status_collector(
                        state["query"],
                        chunks,
                        state["principal"],
                    )
                    if isinstance(candidate, SectionInventoryResult):
                        inv_result = candidate
                if inv_result is not None:
                    chunks = inv_result.chunks
                    if inv_result.truncated:
                        reason = inv_result.truncation_reason or "configured limit"
                        context_note = (
                            "Completeness notice: Section inventory scanning stopped at "
                            f"the configured limit ({reason}) before reaching the next "
                            "parent section heading. This list may be incomplete; "
                            "explicitly disclose that the inventory may be incomplete "
                            "and do not claim it is exhaustive."
                        )
                elif callable(plain_collector):
                    inventory = plain_collector(
                        state["query"],
                        chunks,
                        state["principal"],
                    )
                    if isinstance(inventory, list) and inventory:
                        chunks = inventory
            elif callable(getattr(retrieval_service, "expand_authorized_neighbors", None)):
                if is_exhaustive_query(state["query"]):
                    chunks = retrieval_service.expand_authorized_neighbors(
                        state["query"],
                        chunks,
                        state["principal"],
                    )
                elif _has_matching_identifier_anchor(state["query"], chunks):
                    anchor_expansion = 4 if requests_section_commentary(state["query"]) else 2
                    chunks = retrieval_service.expand_authorized_neighbors(
                        state["query"],
                        chunks,
                        state["principal"],
                        max_expansion=anchor_expansion,
                    )
                if _has_orphaned_heading_candidate(state["query"], chunks) and callable(
                    getattr(retrieval_service, "expand_orphaned_heading_neighbors", None)
                ):
                    expanded = retrieval_service.expand_orphaned_heading_neighbors(
                        state["query"],
                        chunks,
                        state["principal"],
                        max_per_anchor=2,
                    )
                    if isinstance(expanded, list):
                        chunks = expanded
        return {"chunks": chunks, "context_note": context_note}

    def route_on_evidence(state: RAGWorkflowState) -> str:
        return "answer" if state.get("chunks") else "abstain"

    def prepare_grounded_answer(state: RAGWorkflowState) -> dict:
        model = model_factory(settings)
        context_note = state.get("context_note")
        if context_note:
            answer, sources = answer_generator(
                state["query"],
                state["chunks"],
                model,
                context_note=context_note,
            )
        else:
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
