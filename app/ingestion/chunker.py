"""Metadata-preserving incremental text chunking for enterprise documents."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from hashlib import sha256

from app.core.config import Settings, get_settings
from app.core.text_normalization import extract_orphaned_trailing_heading
from app.ingestion.loader import LoadedDocument


@dataclass(frozen=True)
class DocumentChunk:
    """A text chunk with its original document metadata."""

    content: str
    metadata: dict


def _find_boundary(text: str, start: int, limit: int) -> int:
    """Find a natural boundary near the maximum chunk length."""

    if limit >= len(text):
        return len(text)

    window = text[start:limit]

    for separator in ("\n\n", "\n", ". ", "? ", "! ", "; ", " "):
        position = window.rfind(separator)
        if position >= len(window) * 0.5:
            boundary = start + position + len(separator)
            if boundary > start:
                return boundary

    return limit


def _iter_split_text(
    text: str,
    chunk_size: int,
    overlap: int,
) -> Iterator[str]:
    """Yield chunks without retaining the complete chunk collection."""

    text = text.strip()
    if not text:
        return

    start = 0
    text_length = len(text)

    while start < text_length:
        limit = min(start + chunk_size, text_length)
        end = _find_boundary(text, start, limit)
        chunk = text[start:end].strip()

        if chunk:
            yield chunk

        if end >= text_length:
            break

        next_start = max(start + 1, end - overlap)
        if next_start <= start:
            next_start = end

        start = next_start


def _split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Compatibility wrapper returning chunks as a list."""

    return list(_iter_split_text(text, chunk_size, overlap))


def iter_document_chunks(
    documents: Iterable[LoadedDocument],
    settings: Settings | None = None,
) -> Iterator[DocumentChunk]:
    """Yield chunks incrementally, processing one source document at a time."""

    active_settings = settings or get_settings()
    chunk_size = active_settings.chunk_size
    overlap = active_settings.chunk_overlap

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")

    previous_doc_id: str | None = None
    pending_heading: str | None = None

    for document in documents:
        if not document.content or not document.content.strip():
            continue

        doc_id = str(document.metadata.get("document_id", ""))
        if doc_id != previous_doc_id:
            pending_heading = None

        # Count in a first pass to preserve existing chunk_count metadata.
        piece_count = sum(1 for _ in _iter_split_text(document.content, chunk_size, overlap))

        metadata_base = dict(document.metadata)
        last_piece = ""

        for index, piece in enumerate(_iter_split_text(document.content, chunk_size, overlap)):
            last_piece = piece
            if index == 0 and pending_heading:
                first_line = next(
                    (line.strip() for line in piece.splitlines() if line.strip()),
                    "",
                )
                if not extract_orphaned_trailing_heading(first_line):
                    piece = f"{pending_heading}\n{piece}"

            metadata = dict(metadata_base)

            identity = "|".join(
                [
                    str(metadata.get("document_id", "")),
                    str(metadata.get("page_number", "")),
                    str(index),
                    piece,
                ]
            )

            metadata.update(
                {
                    "chunk_id": sha256(identity.encode("utf-8")).hexdigest(),
                    "chunk_index": index,
                    "chunk_count": piece_count,
                    "chunk_size": len(piece),
                }
            )

            yield DocumentChunk(content=piece, metadata=metadata)

        pending_heading = extract_orphaned_trailing_heading(last_piece)
        previous_doc_id = doc_id


def chunk_documents(
    documents: Iterable[LoadedDocument],
    settings: Settings | None = None,
) -> list[DocumentChunk]:
    """Compatibility wrapper returning all generated chunks as a list."""

    return list(iter_document_chunks(documents, settings))
