"""Shared authorized document operations used by LangGraph and MCP."""

from app.schemas.extraction import ExtractionField
from app.services.structured_extraction import extract_structured_fields


def build_retrieval_query(fields: list[ExtractionField]) -> str:
    """Build a focused, deduplicated query from extraction fields."""

    terms = []
    seen = set()

    for field in fields:
        for candidate in (field.name, field.description, *field.aliases):
            if not isinstance(candidate, str):
                continue

            normalized = " ".join(candidate.split())
            key = normalized.casefold()

            if normalized and key not in seen:
                seen.add(key)
                terms.append(normalized)

    return " ".join(terms)


def search_authorized_documents(
    query: str,
    principal,
    retrieval_service,
    top_k: int = 5,
):
    """Search documents using the caller's authenticated identity."""

    if not isinstance(query, str) or not query.strip() or len(query) > 4000:
        raise ValueError("Query must contain 1 to 4000 characters.")

    if not 1 <= top_k <= 20:
        raise ValueError("top_k must be between 1 and 20.")

    if principal is None:
        raise ValueError("An authenticated principal is required.")

    return retrieval_service.search(query.strip(), principal, top_k)


def extract_authorized_document_fields(
    query: str,
    fields: list[ExtractionField],
    principal,
    retrieval_service,
    top_k: int = 5,
) -> dict:
    """Extract typed fields from passages authorized for the caller."""

    if principal is None:
        raise ValueError("An authenticated principal is required.")

    retrieval_query = build_retrieval_query(fields)

    if not retrieval_query:
        raise ValueError("At least one extraction field must be searchable.")

    chunks = search_authorized_documents(
        retrieval_query,
        principal,
        retrieval_service,
        top_k,
    )

    return {
        **extract_structured_fields(fields, chunks),
        "query": query,
        "results_count": len(chunks),
    }
