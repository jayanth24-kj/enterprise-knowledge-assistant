"""Authenticated MCP tools backed by shared enterprise document operations."""

from typing import Any

from mcp.server.fastmcp import Context, FastMCP
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request

from app.api.routes.retrieval import (
    get_authenticated_principal,
    get_retrieval_service,
    serialize_result,
)
from app.retrieval.chroma_store import (
    DocumentAccessDeniedError,
    DocumentNotFoundError,
)
from app.schemas.extraction import ExtractionRequest
from app.tools.document_tools import extract_authorized_document_fields
from app.tools.document_tools import search_authorized_documents as search_documents


def _normalize_document_id(document_id: str | None) -> str | None:
    """Validate and normalize an optional document_id matching REST endpoints."""
    if document_id is None:
        return None
    if not isinstance(document_id, str):
        raise ValueError("document_id must be a string.")
    cleaned = document_id.strip()
    if not cleaned:
        return None
    if len(cleaned) > 256:
        raise ValueError("document_id must contain 1 to 256 characters.")
    return cleaned


def create_mcp_server() -> FastMCP:
    """Create a fresh MCP server with authenticated document tools."""

    server = FastMCP(
        name="Enterprise Knowledge Assistant",
        instructions=(
            "Search and extract information from enterprise documents. "
            "All operations require the authenticated user's Entra identity "
            "and return only documents authorized for that user."
        ),
        streamable_http_path="/",
        stateless_http=True,
        json_response=True,
    )

    def get_request(ctx: Context) -> Request:
        """Resolve the original authenticated HTTP request."""

        request = getattr(ctx.request_context, "request", None)

        if not isinstance(request, Request):
            raise RuntimeError(
                "The authenticated HTTP request context is unavailable."
            )

        return request

    @server.tool(
        name="search_authorized_documents",
        description=(
            "Semantically search enterprise documents accessible to the "
            "authenticated user. Optionally restrict search to a single "
            "authorized document_id. Returns authorized passages with source metadata."
        ),
    )
    async def search_authorized_documents(
        query: str,
        ctx: Context,
        top_k: int = 5,
        document_id: str | None = None,
    ) -> dict[str, Any]:
        """Search only documents authorized for the caller."""

        normalized_doc_id = _normalize_document_id(document_id)
        request = get_request(ctx)
        principal = get_authenticated_principal(request)
        service = await run_in_threadpool(get_retrieval_service, request)

        try:
            chunks = await run_in_threadpool(
                lambda: search_documents(
                    query,
                    principal,
                    service,
                    top_k,
                    document_id=normalized_doc_id,
                )
            )
        except DocumentAccessDeniedError:
            return {
                "status": "forbidden",
                "error": "access_denied",
                "message": "You are not authorized to access the selected document.",
                "query": query.strip(),
                "results_count": 0,
                "results": [],
            }
        except DocumentNotFoundError:
            return {
                "status": "not_found",
                "error": "document_not_found",
                "message": "Selected document was not found.",
                "query": query.strip(),
                "results_count": 0,
                "results": [],
            }

        results = [serialize_result(chunk).model_dump() for chunk in chunks]

        return {
            "status": "success",
            "query": query.strip(),
            "results_count": len(results),
            "results": results,
        }

    @server.tool(
        name="extract_structured_fields",
        description=(
            "Extract named text, date, time, number, currency, email, or phone "
            "fields from enterprise documents accessible to the authenticated user. "
            "Optionally restrict extraction to a single authorized document_id. "
            "External document processing requires allow_external_processing=true "
            "and server approval; otherwise extraction remains local."
        ),
    )
    async def extract_structured_fields_tool(
        query: str,
        fields: list[dict[str, Any]],
        ctx: Context,
        top_k: int = 5,
        allow_external_processing: bool = False,
        document_id: str | None = None,
    ) -> dict[str, Any]:
        """Extract typed fields from authorized document passages."""

        payload = ExtractionRequest(
            query=query,
            fields=fields,
            top_k=top_k,
            allow_external_processing=allow_external_processing,
            document_id=document_id,
        )

        request = get_request(ctx)
        principal = get_authenticated_principal(request)
        service = await run_in_threadpool(get_retrieval_service, request)

        try:
            return await run_in_threadpool(
                extract_authorized_document_fields,
                payload.query,
                payload.fields,
                principal,
                service,
                payload.top_k,
                settings=request.app.state.settings,
                allow_external_processing=payload.allow_external_processing,
                document_id=payload.document_id,
            )
        except DocumentAccessDeniedError:
            return {
                "status": "forbidden",
                "error": "access_denied",
                "message": "You are not authorized to access the selected document.",
                "query": payload.query,
                "results_count": 0,
                "fields_count": len(payload.fields or []),
                "fields": [],
            }
        except DocumentNotFoundError:
            return {
                "status": "not_found",
                "error": "document_not_found",
                "message": "Selected document was not found.",
                "query": payload.query,
                "results_count": 0,
                "fields_count": len(payload.fields or []),
                "fields": [],
            }

    return server


mcp_server = create_mcp_server()
