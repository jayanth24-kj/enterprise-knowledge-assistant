"""Secure document ingestion API."""

import asyncio
import logging
import tempfile
from pathlib import Path
from threading import Event
from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from app.embeddings.factory import create_embedding_runtime
from app.embeddings.nvidia import EmbeddingError
from app.ingestion.loader import SUPPORTED_EXTENSIONS, DocumentLoadError
from app.ingestion.security import (
    DocumentClassification,
    DocumentSecurityMetadata,
)
from app.retrieval.chroma_store import ChromaVectorStore, VectorStoreError
from app.services.ingestion_service import (
    DocumentIngestionService,
    IngestionError,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/documents", tags=["Documents"])


class IngestionResponse(BaseModel):
    """Successful document ingestion response."""

    status: str
    document_id: str
    source: str
    file_type: str
    pages_processed: int
    chunks_created: int
    request_id: str


class DocumentListItem(BaseModel):
    """Safe document summary returned to authorized users."""

    document_id: str
    source: str
    file_type: str
    classification: str
    department: str | None = None
    chunks_count: int
    pages_processed: int


class DocumentListResponse(BaseModel):
    """Authenticated document listing response."""

    documents: list[DocumentListItem]
    count: int
    request_id: str


def get_ingestion_service(request: Request) -> DocumentIngestionService:
    """Resolve or lazily initialize the configured ingestion service."""

    existing = getattr(request.app.state, "ingestion_service", None)

    if existing is not None:
        return existing

    settings = request.app.state.settings

    try:
        embeddings, vector_settings = create_embedding_runtime(settings)
        vector_store = ChromaVectorStore(
            embedding_provider=embeddings,
            settings=vector_settings,
        )
        service = DocumentIngestionService(
            vector_store=vector_store,
            settings=vector_settings,
        )
    except (EmbeddingError, VectorStoreError, ValueError) as exc:
        logger.warning(
            "Ingestion provider initialization failed | error_type=%s",
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=503,
            detail="Document ingestion provider is not configured or unavailable.",
        ) from exc

    request.app.state.ingestion_service = service
    return service


@router.post(
    "/upload",
    response_model=IngestionResponse,
    status_code=201,
)
async def upload_document(
    request: Request,
    file: Annotated[UploadFile, File()],
    classification: Annotated[str, Form()],
    department: Annotated[str, Form()] = "",
) -> IngestionResponse:
    """Validate, classify, and ingest one PDF, TXT, or Markdown file."""

    settings = request.app.state.settings
    request_id = getattr(request.state, "request_id", "unknown")
    principal = getattr(request.state, "principal", None)

    if (
        principal is None
        or getattr(principal, "is_authenticated", False) is not True
        or not isinstance(getattr(principal, "user_id", None), str)
        or not principal.user_id.strip()
    ):
        raise HTTPException(
            status_code=401,
            detail="Authentication is required for document upload.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    filename = file.filename or ""

    if (
        not filename
        or len(filename) > 255
        or "/" in filename
        or "\\" in filename
        or "\x00" in filename
        or filename in {".", ".."}
    ):
        raise HTTPException(
            status_code=400,
            detail="A valid filename is required.",
        )

    suffix = Path(filename).suffix.lower()

    if suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail="Unsupported file type. Upload PDF, TXT, or Markdown.",
        )

    try:
        document_classification = DocumentClassification(classification.strip().lower())
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail="Unsupported document classification.",
        ) from exc

    try:
        security_metadata = DocumentSecurityMetadata(
            classification=document_classification,
            owner_id=principal.user_id,
            department=department,
            # Roles are assigned only through a trusted administrative workflow.
            allowed_roles=(),
        )
    except (TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=422,
            detail="Document security metadata is invalid.",
        ) from exc

    ingestion_service = get_ingestion_service(request)
    maximum_bytes = settings.max_upload_size_mb * 1024 * 1024
    total_bytes = 0

    try:
        with tempfile.TemporaryDirectory(prefix="eka-upload-") as directory:
            temporary_path = Path(directory) / filename

            with temporary_path.open("wb") as destination:
                while True:
                    content = await file.read(1024 * 1024)

                    if not content:
                        break

                    total_bytes += len(content)

                    if total_bytes > maximum_bytes:
                        raise HTTPException(
                            status_code=413,
                            detail="Uploaded document exceeds the configured size limit.",
                        )

                    destination.write(content)

            if total_bytes == 0:
                raise HTTPException(
                    status_code=400,
                    detail="Uploaded document is empty.",
                )

            cancellation_event = Event()

            worker_task = asyncio.create_task(
                run_in_threadpool(
                    ingestion_service.ingest_file,
                    temporary_path,
                    security_metadata=security_metadata,
                    cancellation_event=cancellation_event,
                )
            )

            async def monitor_disconnect():
                while not worker_task.done():
                    if await request.is_disconnected():
                        cancellation_event.set()
                        return
                    await asyncio.sleep(0.25)

            monitor_task = asyncio.create_task(monitor_disconnect())

            try:
                result = await worker_task
            finally:
                monitor_task.cancel()
                await asyncio.gather(monitor_task, return_exceptions=True)

        return IngestionResponse(
            status="ingested",
            document_id=result.document_id,
            source=result.source,
            file_type=result.file_type,
            pages_processed=result.pages_processed,
            chunks_created=result.chunks_created,
            request_id=request_id,
        )

    except HTTPException:
        raise
    except DocumentLoadError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc
    except (VectorStoreError, IngestionError, EmbeddingError) as exc:
        logger.exception(
            "Document ingestion failed | request_id=%s | error_type=%s",
            request_id,
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=503,
            detail="Document ingestion could not be completed.",
        ) from exc
    except Exception as exc:
        logger.exception(
            "Unexpected document ingestion error | request_id=%s | error_type=%s",
            request_id,
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=500,
            detail="An unexpected document ingestion error occurred.",
        ) from exc
    finally:
        await file.close()


@router.get("", response_model=DocumentListResponse)
async def list_documents(request: Request) -> DocumentListResponse:
    """List documents accessible to the authenticated principal."""
    principal = getattr(request.state, "principal", None)
    request_id = getattr(request.state, "request_id", "unknown")

    if (
        principal is None
        or getattr(principal, "is_authenticated", False) is not True
        or not isinstance(getattr(principal, "user_id", None), str)
        or not principal.user_id.strip()
    ):
        raise HTTPException(
            status_code=401,
            detail="Authentication is required to list documents.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        service = get_ingestion_service(request)
        documents = await run_in_threadpool(service.list_documents, principal)
        return DocumentListResponse(
            documents=documents,
            count=len(documents),
            request_id=request_id,
        )
    except (VectorStoreError, IngestionError, EmbeddingError) as exc:
        logger.exception(
            "Document listing failed | request_id=%s | error_type=%s",
            request_id,
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=503,
            detail="Document listing could not be completed.",
        ) from exc
    except Exception as exc:
        logger.exception(
            "Unexpected document listing error | request_id=%s",
            request_id,
        )
        raise HTTPException(
            status_code=500,
            detail="An unexpected document listing error occurred.",
        ) from exc


@router.delete("/{document_id}")
async def delete_document(
    document_id: str,
    request: Request,
) -> dict[str, int | str]:
    """Delete a document only when the authenticated user owns every chunk."""

    principal = getattr(request.state, "principal", None)
    request_id = getattr(request.state, "request_id", "unknown")

    if (
        principal is None
        or getattr(principal, "is_authenticated", False) is not True
        or not isinstance(getattr(principal, "user_id", None), str)
        or not principal.user_id.strip()
    ):
        raise HTTPException(
            status_code=401,
            detail="Authentication is required for document deletion.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if not document_id.strip():
        raise HTTPException(
            status_code=400,
            detail="A valid document identifier is required.",
        )

    try:
        service = get_ingestion_service(request)
        deleted_chunks = await run_in_threadpool(
            service.delete_document,
            document_id,
            principal,
        )

        if deleted_chunks == 0:
            raise HTTPException(
                status_code=404,
                detail="Document not found.",
            )

        return {
            "status": "deleted",
            "document_id": document_id,
            "chunks_deleted": deleted_chunks,
            "request_id": request_id,
        }

    except HTTPException:
        raise
    except (VectorStoreError, IngestionError, EmbeddingError) as exc:
        logger.exception(
            "Document deletion failed | request_id=%s | error_type=%s",
            request_id,
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=503,
            detail="Document deletion could not be completed.",
        ) from exc
    except Exception as exc:
        logger.exception(
            "Unexpected document deletion error | request_id=%s | error_type=%s",
            request_id,
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=500,
            detail="An unexpected document deletion error occurred.",
        ) from exc
