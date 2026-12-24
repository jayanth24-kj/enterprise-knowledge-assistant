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
from app.workflows.document_workflow import execute_document_workflow

logger = logging.getLogger(__name__)


def _build_retrieval_query(fields) -> str:
    """Build a focused semantic-search query from the requested fields."""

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


router = APIRouter(prefix="/retrieval", tags=["Structured Extraction"])


@router.post("/extract")
async def extract_document_fields(
    payload: ExtractionRequest,
    request: Request,
) -> dict:
    """Extract fields through an authorized LangGraph workflow."""

    request_id = getattr(request.state, "request_id", "unknown")
    principal = get_authenticated_principal(request)
    service = get_retrieval_service(request)
    settings = request.app.state.settings

    fields = payload.fields
    schema_generation = "explicit"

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
            schema_generation = "automatic"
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
        if not _build_retrieval_query(fields):
            raise HTTPException(
                status_code=422,
                detail=(
                    "At least one extraction field must contain a searchable "
                    "name or alias."
                ),
            )

        result = await run_in_threadpool(
            execute_document_workflow,
            "extract",
            payload.query,
            principal,
            service,
            payload.top_k,
            fields=fields,
        )

        return {
            **result,
            "request_id": request_id,
            "schema_generation": schema_generation,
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
