"""Authorized structured extraction API."""

import logging

from fastapi import APIRouter, HTTPException, Request
from starlette.concurrency import run_in_threadpool

from app.api.routes.retrieval import (
    get_authenticated_principal,
    get_retrieval_service,
)
from app.schemas.extraction import ExtractionRequest
from app.services.extraction_schema_generator import (
    ExtractionSchemaGenerationError,
    generate_extraction_fields,
)
from app.services.structured_extraction import extract_structured_fields

logger = logging.getLogger(__name__)


def _build_retrieval_query(fields) -> str:
    """Build a focused semantic-search query from the requested fields."""

    terms = []
    seen = set()

    for field in fields:
        candidates = [
            field.name,
            field.description,
            *field.aliases,
        ]

        for candidate in candidates:
            if not isinstance(candidate, str):
                continue

            normalized = " ".join(candidate.split())
            key = normalized.casefold()

            if normalized and key not in seen:
                seen.add(key)
                terms.append(normalized)

    return " ".join(terms)


router = APIRouter(prefix="/retrieval", tags=["Structured Extraction"])


@router.post("/extract")
async def extract_document_fields(
    payload: ExtractionRequest,
    request: Request,
) -> dict:
    """Extract fields from authorized passages, optionally generating the schema."""

    request_id = getattr(request.state, "request_id", "unknown")
    principal = get_authenticated_principal(request)
    service = get_retrieval_service(request)
    settings = request.app.state.settings

    fields = payload.fields

    if fields is None:
        if not settings.extraction_schema_external_data_enabled:
            raise HTTPException(
                status_code=403,
                detail=(
                    "Automatic extraction field generation is disabled. "
                    "It requires explicit approval to send the extraction "
                    "instruction to the configured LLM provider."
                ),
            )

        try:
            fields = await run_in_threadpool(
                generate_extraction_fields,
                payload.query,
                settings,
            )
        except ExtractionSchemaGenerationError as exc:
            logger.warning(
                "Extraction schema generation failed | request_id=%s",
                request_id,
            )
            raise HTTPException(
                status_code=503,
                detail="Automatic extraction field generation could not be completed.",
            ) from exc

    try:
        retrieval_query = _build_retrieval_query(fields)

        if not retrieval_query:
            raise HTTPException(
                status_code=422,
                detail="At least one extraction field must contain a searchable name or alias.",
            )

        chunks = await run_in_threadpool(
            service.search,
            retrieval_query,
            principal,
            payload.top_k,
        )

        result = await run_in_threadpool(
            extract_structured_fields,
            fields,
            chunks,
        )

        return {
            **result,
            "query": payload.query,
            "results_count": len(chunks),
            "request_id": request_id,
            "schema_generation": "automatic" if payload.fields is None else "explicit",
        }

    except HTTPException:
        raise
    except Exception as exc:
        logger.exception(
            "Structured extraction failed | request_id=%s | error_type=%s",
            request_id,
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=503,
            detail="Structured extraction could not be completed.",
        ) from exc
