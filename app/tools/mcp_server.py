"""Authenticated MCP tools for enterprise document retrieval and extraction."""

from typing import Any

from mcp.server.fastmcp import Context, FastMCP
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request

from app.api.routes.retrieval import (
    get_authenticated_principal,
    get_retrieval_service,
    serialize_result,
)
from app.schemas.extraction import ExtractionRequest
from app.services.structured_extraction import extract_structured_fields


def create_mcp_server() -> FastMCP:
    """Create a fresh MCP server with the enterprise document tools."""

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
        """Resolve the original Starlette request from the MCP context."""

        request_context = ctx.request_context
        request = getattr(request_context, "request", None)

        if not isinstance(request, Request):
            raise RuntimeError("The authenticated HTTP request context is unavailable.")

        return request

    @server.tool(
        name="search_authorized_documents",
        description=(
            "Semantically search enterprise documents accessible to the "
            "authenticated user. Returns authorized passages with source metadata."
        ),
    )
    async def search_authorized_documents(
        query: str,
        ctx: Context,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Search only documents authorized for the caller."""

        if not query.strip() or len(query) > 4000:
            raise ValueError("Query must contain 1 to 4000 characters.")

        if not 1 <= top_k <= 20:
            raise ValueError("top_k must be between 1 and 20.")

        request = get_request(ctx)
        principal = get_authenticated_principal(request)
        service = await run_in_threadpool(get_retrieval_service, request)

        chunks = await run_in_threadpool(
            service.search,
            query.strip(),
            principal,
            top_k,
        )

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
            "Extraction is deterministic and uses local authorized passages only."
        ),
    )
    async def extract_structured_fields_tool(
        query: str,
        fields: list[dict[str, Any]],
        ctx: Context,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Extract typed fields from authorized document passages."""

        payload = ExtractionRequest(
            query=query,
            fields=fields,
            top_k=top_k,
        )

        request = get_request(ctx)
        principal = get_authenticated_principal(request)
        service = await run_in_threadpool(get_retrieval_service, request)

        chunks = await run_in_threadpool(
            service.search,
            payload.query,
            principal,
            payload.top_k,
        )

        result = await run_in_threadpool(
            extract_structured_fields,
            payload.fields,
            chunks,
        )

        return {
            **result,
            "query": payload.query,
            "results_count": len(chunks),
        }

    return server


mcp_server = create_mcp_server()
