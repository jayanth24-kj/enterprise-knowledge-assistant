"""LangChain tool adapters for authorized enterprise document operations."""

from langchain_core.tools import StructuredTool

from app.schemas.extraction import ExtractionField
from app.tools.document_tools import (
    extract_authorized_document_fields,
    search_authorized_documents,
)


def create_document_tools(
    principal,
    retrieval_service,
    *,
    settings=None,
    allow_external_processing: bool = False,
) -> dict:
    """Create request-scoped tools bound to the authenticated principal."""

    def search_documents(
        query: str,
        top_k: int = 5,
        document_id: str | None = None,
    ):
        return search_authorized_documents(
            query,
            principal,
            retrieval_service,
            top_k,
            document_id=document_id,
        )

    def extract_fields(
        query: str,
        fields: list[ExtractionField],
        top_k: int = 5,
        document_id: str | None = None,
    ) -> dict:
        return extract_authorized_document_fields(
            query,
            fields,
            principal,
            retrieval_service,
            top_k,
            settings=settings,
            allow_external_processing=allow_external_processing,
            document_id=document_id,
        )

    search_tool = StructuredTool.from_function(
        func=search_documents,
        name="search_authorized_documents",
        description=(
            "Search enterprise documents authorized for the authenticated user. "
            "Returns relevant passages with source metadata."
        ),
    )

    extraction_tool = StructuredTool.from_function(
        func=extract_fields,
        name="extract_structured_fields",
        description=(
            "Extract typed fields from enterprise documents authorized for "
            "the authenticated user. External interpretation requires explicit "
            "request consent and server policy approval."
        ),
    )

    return {
        search_tool.name: search_tool,
        extraction_tool.name: extraction_tool,
    }
