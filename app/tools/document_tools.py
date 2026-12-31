"""Shared authorized document operations used by LangGraph and MCP."""

import logging
import re

from app.core.text_normalization import extract_identifiers
from app.schemas.extraction import ExtractionField, ExtractionRequest
from app.services.llm_extraction import ExtractionModelError, extract_field_with_llm
from app.services.structured_extraction import extract_structured_fields

logger = logging.getLogger(__name__)


def _normalize_term(value: str) -> str:
    """Normalize snake_case and plain hyphens while preserving compound IDs (e.g., AC-2)."""
    spaced = value.replace("_", " ")
    # Only replace hyphens that are NOT joining a letter prefix to a numeric ID.
    spaced = re.sub(r"(?<![A-Za-z])-|-(?!\d)", " ", spaced)
    return " ".join(spaced.split())


def build_retrieval_query(
    field: ExtractionField,
    context: str | None = None,
) -> str:
    """Build a focused, deduplicated retrieval query for one requested field."""
    raw_terms: list[str] = []
    seen: set[str] = set()

    for candidate in (field.name, field.description, *field.aliases):
        if not isinstance(candidate, str):
            continue

        normalized = _normalize_term(candidate)
        key = normalized.casefold()

        if normalized and key not in seen:
            seen.add(key)
            raw_terms.append(normalized)

    # Drop shorter terms that are already wholly contained in a longer term
    # (as a word-bounded phrase) to prevent duplicate-keyword query bloat.
    filtered: list[str] = []
    for index, term in enumerate(raw_terms):
        pattern = re.compile(rf"(?<!\w){re.escape(term)}(?!\w)", re.IGNORECASE)
        subsumed = any(
            other_index != index
            and len(other) > len(term)
            and pattern.search(other)
            for other_index, other in enumerate(raw_terms)
        )
        if not subsumed:
            filtered.append(term)

    field_query = " ".join(filtered)
    if field_query:
        return field_query[:4000]

    normalized_context = " ".join(context.split()) if isinstance(context, str) else ""
    return normalized_context[:4000]


def search_authorized_documents(
    query: str,
    principal,
    retrieval_service,
    top_k: int = 5,
    *,
    document_id: str | None = None,
):
    """Search documents using the caller's authenticated identity."""

    if not isinstance(query, str) or not query.strip() or len(query) > 4000:
        raise ValueError("Query must contain 1 to 4000 characters.")

    if not 1 <= top_k <= 20:
        raise ValueError("top_k must be between 1 and 20.")

    if principal is None:
        raise ValueError("An authenticated principal is required.")

    if document_id is not None:
        cleaned_doc_id = document_id.strip() if isinstance(document_id, str) else ""
        if not cleaned_doc_id or len(cleaned_doc_id) > 256:
            raise ValueError("document_id must contain 1 to 256 characters.")
        return retrieval_service.search(
            query.strip(),
            principal,
            top_k,
            document_id=cleaned_doc_id,
        )

    return retrieval_service.search(query.strip(), principal, top_k)


def _has_matching_id_heading(content: str, identifiers: set[str]) -> bool:
    """Return True if content contains a heading line starting with one of identifiers."""
    for line in content.splitlines():
        match = re.match(
            r"^\s*([A-Za-z]{1,10}[-.]?\d+(?:\.\d+)*)(?![A-Za-z0-9(])\s+[A-Z]",
            line,
        )
        if match and match.group(1).casefold() in identifiers:
            return True
    return False


def _retrieve_section_scoped_chunks(
    query: str,
    principal,
    retrieval_service,
    top_k: int,
    *,
    document_id: str | None = None,
) -> list:
    """Retrieve and expand authorized chunks scoped to requested compound identifier(s)."""
    identifiers = extract_identifiers(query)
    if not identifiers:
        return []

    anchor_candidates = search_authorized_documents(
        query,
        principal,
        retrieval_service,
        max(top_k, 5),
        document_id=document_id,
    )
    if not anchor_candidates:
        return []

    heading_anchors = [
        ch
        for ch in anchor_candidates
        if (
            document_id is None
            or str(getattr(ch, "metadata", {}).get("document_id", "")) == document_id
        )
        and _has_matching_id_heading(getattr(ch, "content", ""), identifiers)
    ]
    if not heading_anchors:
        return []

    # Expand contiguous continuation chunks for each matching section anchor
    # (preserving cross-document conflicts if two documents define the same ID).
    scoped: list = []
    seen_ids: set[tuple[str, str]] = set()
    expand_fn = getattr(retrieval_service, "expand_authorized_neighbors", None)

    for anchor in heading_anchors:
        if callable(expand_fn):
            expanded = expand_fn(query, [anchor], principal)
        else:
            expanded = [anchor]
        anchor_doc_id = str(getattr(anchor, "metadata", {}).get("document_id", ""))
        for ch in expanded:
            meta = getattr(ch, "metadata", {})
            doc_id = str(meta.get("document_id", ""))
            chunk_id = str(meta.get("chunk_id", ""))
            if doc_id != anchor_doc_id:
                continue
            if document_id is not None and doc_id != document_id:
                continue
            key = (doc_id, chunk_id)
            if key not in seen_ids:
                seen_ids.add(key)
                scoped.append(ch)

    return scoped


def extract_authorized_document_fields(
    query: str,
    fields: list[ExtractionField],
    principal,
    retrieval_service,
    top_k: int = 5,
    *,
    settings=None,
    allow_external_processing: bool = False,
    document_id: str | None = None,
) -> dict:
    """Retrieve and extract each field only from the caller's authorized passages."""

    if principal is None:
        raise ValueError("An authenticated principal is required.")

    validated_request = ExtractionRequest(
        query=query,
        fields=fields,
        top_k=top_k,
        document_id=document_id,
    )
    fields = validated_request.fields or []
    scoped_doc_id = validated_request.document_id

    if scoped_doc_id is not None and callable(
        getattr(retrieval_service, "validate_document_access", None)
    ):
        retrieval_service.validate_document_access(scoped_doc_id, principal)

    use_llm = bool(
        allow_external_processing
        and settings is not None
        and settings.llm_external_data_enabled
    )

    scoped_chunks = _retrieve_section_scoped_chunks(
        query,
        principal,
        retrieval_service,
        top_k,
        document_id=scoped_doc_id,
    )
    compact_chunks: list | None = None

    field_chunks = {}
    model_candidates = {}
    llm_assistance_statuses = {}
    unique_chunks = {}
    model = None
    model_unavailable = False

    for field_index, field in enumerate(fields):
        if scoped_chunks:
            chunks = list(scoped_chunks)
        else:
            retrieval_query = build_retrieval_query(field, query)
            if not retrieval_query:
                raise ValueError(f"Field {field.name!r} has no searchable description.")

            chunks = search_authorized_documents(
                retrieval_query,
                principal,
                retrieval_service,
                top_k,
                document_id=scoped_doc_id,
            )
            if scoped_doc_id is not None:
                chunks = [
                    ch
                    for ch in chunks
                    if str(getattr(ch, "metadata", {}).get("document_id", ""))
                    == scoped_doc_id
                ]
                if not chunks and callable(
                    getattr(retrieval_service, "get_authorized_document_chunks", None)
                ):
                    if compact_chunks is None:
                        loaded_compact = retrieval_service.get_authorized_document_chunks(
                            scoped_doc_id,
                            principal,
                        )
                        compact_chunks = [
                            ch
                            for ch in loaded_compact
                            if str(getattr(ch, "metadata", {}).get("document_id", ""))
                            == scoped_doc_id
                        ]
                    if compact_chunks:
                        chunks = list(compact_chunks)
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
            prefer_llm_for_free_text=use_llm,
        ),
        "query": query,
        "results_count": len(unique_chunks),
        "llm_assisted": any(
            status == "succeeded" for status in llm_assistance_statuses.values()
        ),
    }
