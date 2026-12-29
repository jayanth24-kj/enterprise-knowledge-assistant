"""Shared authorized document operations used by LangGraph and MCP."""

import logging

from app.schemas.extraction import ExtractionField, ExtractionRequest
from app.services.llm_extraction import ExtractionModelError, extract_field_with_llm
from app.services.structured_extraction import extract_structured_fields

logger = logging.getLogger(__name__)


def build_retrieval_query(field: ExtractionField) -> str:
    """Build a focused retrieval query for one requested field."""
    terms = []
    seen = set()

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
    *,
    settings=None,
    allow_external_processing: bool = False,
) -> dict:
    """Retrieve and extract each field only from the caller's authorized passages."""

    if principal is None:
        raise ValueError("An authenticated principal is required.")

    validated_request = ExtractionRequest(
        query=query,
        fields=fields,
        top_k=top_k,
    )
    fields = validated_request.fields or []

    use_llm = bool(
        allow_external_processing
        and settings is not None
        and settings.llm_external_data_enabled
    )

    field_chunks = {}
    model_candidates = {}
    llm_assistance_statuses = {}
    unique_chunks = {}
    model = None
    model_unavailable = False

    for field_index, field in enumerate(fields):
        retrieval_query = build_retrieval_query(field)
        if not retrieval_query:
            raise ValueError(f"Field {field.name!r} has no searchable description.")

        chunks = search_authorized_documents(
            retrieval_query,
            principal,
            retrieval_service,
            top_k,
        )
        field_chunks[field.name] = chunks

        for chunk in chunks:
            metadata = getattr(chunk, "metadata", {})
            identity = (
                str(metadata.get("document_id", "")),
                str(metadata.get("chunk_id", "")),
            )
            unique_chunks.setdefault(identity, chunk)

        if use_llm and chunks:
            if model_unavailable:
                llm_assistance_statuses[field.name] = "failed"
                continue

            try:
                from app.llm.provider import LLMConfigurationError, build_chat_model

                if model is None:
                    model = build_chat_model(settings)
                model_candidates[field.name] = extract_field_with_llm(
                    field,
                    chunks,
                    model,
                    context=query,
                )
                llm_assistance_statuses[field.name] = "succeeded"
            except (ExtractionModelError, LLMConfigurationError) as exc:
                llm_assistance_statuses[field.name] = "failed"
                if model is None:
                    model_unavailable = True
                logger.warning(
                    "Optional extraction assistance failed | field_index=%d | error_type=%s",
                    field_index,
                    type(exc).__name__,
                )

    return {
        **extract_structured_fields(
            fields,
            field_chunks=field_chunks,
            model_candidates=model_candidates,
            llm_assistance_statuses=llm_assistance_statuses,
        ),
        "query": query,
        "results_count": len(unique_chunks),
        "llm_assisted": any(
            status == "succeeded" for status in llm_assistance_statuses.values()
        ),
    }
