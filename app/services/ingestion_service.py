"""Document ingestion orchestration service."""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from time import perf_counter

from app.core.config import Settings
from app.ingestion.chunker import iter_document_chunks
from app.ingestion.loader import DocumentLoadError, iter_loaded_documents
from app.ingestion.security import DocumentSecurityMetadata
from app.retrieval.chroma_store import ChromaVectorStore, VectorStoreError

logger = logging.getLogger(__name__)


class IngestionError(RuntimeError):
    """Raised when document ingestion cannot be completed."""


@dataclass(frozen=True)
class IngestionResult:
    """Structured result returned after successful document ingestion."""

    document_id: str
    source: str
    file_type: str
    pages_processed: int
    chunks_created: int


class DocumentIngestionService:
    """Coordinates loading, security metadata, chunking, and persistence."""

    def __init__(
        self,
        vector_store: ChromaVectorStore,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or Settings()
        self.vector_store = vector_store

    def ingest_file(
        self,
        file_path: str | Path,
        *,
        security_metadata: DocumentSecurityMetadata,
        cancellation_event: Event | None = None,
        progress_callback: Callable[[str, int], None] | None = None,
    ) -> IngestionResult:
        """Ingest one supported document using an explicit access policy."""

        started_at = perf_counter()

        if not isinstance(security_metadata, DocumentSecurityMetadata):
            raise ValueError("Explicit DocumentSecurityMetadata is required for ingestion.")

        if progress_callback is not None:
            progress_callback("extracting", 0)

        loaded_documents = iter_loaded_documents(
            file_path,
            settings=self.settings,
            security_metadata=security_metadata,
        )

        expected_chunk_count = 0
        document_id = None
        page_numbers = set()
        first_metadata = {}

        def chunk_stream():
            nonlocal document_id, expected_chunk_count

            for document in loaded_documents:
                metadata = document.metadata
                loaded_document_id = metadata.get("document_id")
                if not isinstance(loaded_document_id, str) or not loaded_document_id:
                    raise IngestionError("Loaded document record has an invalid document ID.")

                if document_id is None:
                    document_id = loaded_document_id
                elif document_id != loaded_document_id:
                    raise IngestionError("Loaded document records have inconsistent document IDs.")

                if not first_metadata:
                    first_metadata.update(metadata)

                page_number = metadata.get("page_number")
                if page_number is not None:
                    page_numbers.add(page_number)

                for chunk in iter_document_chunks(
                    [document],
                    settings=self.settings,
                ):
                    expected_chunk_count += 1
                    if progress_callback is not None:
                        progress_callback("chunking", expected_chunk_count)
                    yield chunk

        try:
            stored_count = self.vector_store.add_chunks(
                chunk_stream(),
                cancellation_event=cancellation_event,
                progress_callback=(
                    lambda count: progress_callback("indexing", count)
                    if progress_callback is not None
                    else None
                ),
            )
        except VectorStoreError as exc:
            if isinstance(exc.__cause__, DocumentLoadError):
                raise exc.__cause__ from exc
            raise

        if document_id is None:
            raise IngestionError("Document loader returned no content.")

        if expected_chunk_count == 0:
            raise IngestionError("Document chunking produced no chunks.")

        if stored_count != expected_chunk_count:
            raise IngestionError("Vector store did not confirm persistence of every chunk.")

        file_type = str(first_metadata["file_type"])
        pages_processed = len(page_numbers)

        logger.info(
            "Document ingestion completed",
            extra={
                "event": "document_ingestion_completed",
                "file_type": file_type,
                "pages_processed": pages_processed,
                "chunks_created": stored_count,
                "duration_seconds": round(perf_counter() - started_at, 4),
            },
        )

        return IngestionResult(
            document_id=document_id,
            source=str(first_metadata["source"]),
            file_type=file_type,
            pages_processed=pages_processed,
            chunks_created=stored_count,
        )

    def list_documents(self, principal) -> list[dict]:
        """List documents visible to an authenticated principal."""
        return self.vector_store.list_documents(principal)

    def delete_document(
        self,
        document_id: str,
        principal,
    ) -> int:
        """Delete a document through the authorization-aware vector store."""

        return self.vector_store.delete_document(document_id, principal)
