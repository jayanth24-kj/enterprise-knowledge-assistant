"""Document ingestion orchestration service."""

from dataclasses import dataclass
from pathlib import Path

from app.core.config import Settings
from app.ingestion.chunker import iter_document_chunks
from app.ingestion.loader import DocumentLoadError, iter_loaded_documents
from app.ingestion.security import DocumentSecurityMetadata
from app.retrieval.chroma_store import ChromaVectorStore, VectorStoreError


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
    chunk_ids: tuple[str, ...]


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
    ) -> IngestionResult:
        """Ingest one supported document using an explicit access policy."""

        if not isinstance(security_metadata, DocumentSecurityMetadata):
            raise ValueError("Explicit DocumentSecurityMetadata is required for ingestion.")

        loaded_documents = iter_loaded_documents(
            file_path,
            settings=self.settings,
            security_metadata=security_metadata,
        )

        expected_chunk_ids = []
        seen_document_ids = set()
        page_numbers = set()
        first_metadata = {}

        def chunk_stream():
            for document in loaded_documents:
                metadata = document.metadata
                document_id = metadata.get("document_id")
                if not isinstance(document_id, str) or not document_id:
                    raise IngestionError("Loaded document record has an invalid document ID.")

                seen_document_ids.add(document_id)
                if len(seen_document_ids) > 1:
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
                    expected_chunk_ids.append(str(chunk.metadata["chunk_id"]))
                    yield chunk

        try:
            stored_count = self.vector_store.add_chunks(chunk_stream())
        except VectorStoreError as exc:
            if isinstance(exc.__cause__, DocumentLoadError):
                raise exc.__cause__ from exc
            raise

        if not seen_document_ids:
            raise IngestionError("Document loader returned no content.")

        if not expected_chunk_ids:
            raise IngestionError("Document chunking produced no chunks.")

        if stored_count != len(expected_chunk_ids):
            raise IngestionError("Vector store did not confirm persistence of every chunk.")

        document_id = next(iter(seen_document_ids))

        return IngestionResult(
            document_id=document_id,
            source=str(first_metadata["source"]),
            file_type=str(first_metadata["file_type"]),
            pages_processed=len(page_numbers),
            chunks_created=stored_count,
            chunk_ids=tuple(expected_chunk_ids),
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
