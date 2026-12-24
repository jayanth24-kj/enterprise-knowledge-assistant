"""Validated document loaders for PDF, TXT and Markdown files."""

from collections.abc import Iterator
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from pypdf import PdfReader

from app.core.config import Settings, get_settings
from app.ingestion.security import DocumentSecurityMetadata

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".markdown"}


class DocumentLoadError(ValueError):
    """Raised when a document cannot be safely loaded."""


@dataclass(frozen=True)
class LoadedDocument:
    """A source document or an individual PDF page."""

    content: str
    metadata: dict


def _read_and_validate(
    path: Path,
    settings: Settings,
) -> tuple[bytes, str]:
    path = Path(path)

    if not path.exists():
        raise DocumentLoadError("Document does not exist.")

    if not path.is_file():
        raise DocumentLoadError("Document path must reference a file.")

    suffix = path.suffix.lower()

    if suffix not in SUPPORTED_EXTENSIONS:
        raise DocumentLoadError(f"Unsupported file type: {suffix or 'no extension'}.")

    try:
        size = path.stat().st_size
    except OSError as exc:
        raise DocumentLoadError("Unable to inspect document.") from exc

    maximum_size = settings.max_upload_size_mb * 1024 * 1024

    if size == 0:
        raise DocumentLoadError("Document is empty.")

    if size > maximum_size:
        raise DocumentLoadError(f"Document exceeds the {settings.max_upload_size_mb} MB limit.")

    try:
        content = path.read_bytes()
    except OSError as exc:
        raise DocumentLoadError("Unable to read document.") from exc

    if len(content) > maximum_size:
        raise DocumentLoadError("Document exceeds the configured size limit.")

    return content, suffix


def _metadata(
    content: bytes,
    filename: str,
    file_type: str,
    security_metadata: DocumentSecurityMetadata,
    policy_configured: bool,
    page_number: int | None = None,
) -> dict:
    metadata = {
        "document_id": sha256(content).hexdigest(),
        "source": filename,
        "file_type": file_type,
    }

    metadata.update(
        security_metadata.to_metadata(
            policy_configured=policy_configured,
        )
    )

    if page_number is not None:
        metadata["page_number"] = page_number

    return metadata


def _stream_file_hash(path: Path) -> str:
    """Calculate a stable document ID without loading the file into memory."""
    digest = sha256()
    try:
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
    except OSError as exc:
        raise DocumentLoadError("Unable to read document.") from exc
    return digest.hexdigest()


def iter_loaded_documents(
    path: str | Path,
    settings: Settings | None = None,
    security_metadata: DocumentSecurityMetadata | None = None,
) -> Iterator[LoadedDocument]:
    """Yield PDF pages incrementally; text files yield one document."""

    active_settings = settings or get_settings()
    active_security = security_metadata or DocumentSecurityMetadata()
    policy_configured = security_metadata is not None
    document_path = Path(path)

    if not document_path.exists():
        raise DocumentLoadError("Document does not exist.")
    if not document_path.is_file():
        raise DocumentLoadError("Document path must reference a file.")

    suffix = document_path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise DocumentLoadError(f"Unsupported file type: {suffix or 'no extension'}.")

    maximum_size = active_settings.max_upload_size_mb * 1024 * 1024
    try:
        size = document_path.stat().st_size
    except OSError as exc:
        raise DocumentLoadError("Unable to inspect document.") from exc

    if size == 0:
        raise DocumentLoadError("Document is empty.")
    if size > maximum_size:
        raise DocumentLoadError(
            f"Document exceeds the {active_settings.max_upload_size_mb} MB limit."
        )

    document_id = _stream_file_hash(document_path)
    filename = document_path.name

    def make_metadata(file_type: str, page_number: int | None = None) -> dict:
        metadata = {
            "document_id": document_id,
            "source": filename,
            "file_type": file_type,
        }
        metadata.update(
            active_security.to_metadata(
                policy_configured=policy_configured,
            )
        )
        if page_number is not None:
            metadata["page_number"] = page_number
        return metadata

    if suffix == ".pdf":
        total_extracted_chars = 0
        yielded_pages = 0

        try:
            with document_path.open("rb") as handle:
                reader = PdfReader(handle, strict=True)

                if reader.is_encrypted:
                    try:
                        decrypted = reader.decrypt("")
                    except Exception as exc:
                        raise DocumentLoadError("Encrypted PDFs are not supported.") from exc
                    if not decrypted:
                        raise DocumentLoadError("Encrypted PDFs are not supported.")

                page_count = len(reader.pages)
                if page_count > active_settings.pdf_max_pages:
                    raise DocumentLoadError("PDF exceeds the configured page limit.")

                for page_index, page in enumerate(reader.pages):
                    try:
                        text = (page.extract_text() or "").strip()
                    except Exception as exc:
                        raise DocumentLoadError(
                            f"Unable to extract PDF page {page_index + 1}."
                        ) from exc

                    if len(text) > active_settings.pdf_max_page_chars:
                        raise DocumentLoadError("PDF page exceeds the configured extraction limit.")

                    total_extracted_chars += len(text)
                    if total_extracted_chars > active_settings.pdf_max_extracted_chars:
                        raise DocumentLoadError(
                            "PDF exceeds the configured total extraction limit."
                        )

                    if not text:
                        continue

                    yielded_pages += 1
                    yield LoadedDocument(
                        content=text,
                        metadata=make_metadata("pdf", page_index + 1),
                    )

        except DocumentLoadError:
            raise
        except Exception as exc:
            raise DocumentLoadError("PDF is malformed or could not be parsed.") from exc

        if yielded_pages == 0:
            raise DocumentLoadError("PDF contains no extractable text.")
        return

    try:
        raw_bytes = document_path.read_bytes()
        if len(raw_bytes) > maximum_size:
            raise DocumentLoadError("Document exceeds the configured size limit.")
        text = raw_bytes.decode("utf-8-sig").strip()
    except UnicodeDecodeError as exc:
        raise DocumentLoadError("Text document must use UTF-8 encoding.") from exc
    except OSError as exc:
        raise DocumentLoadError("Unable to read document.") from exc

    if not text:
        raise DocumentLoadError("Document contains no extractable text.")

    file_type = "markdown" if suffix in {".md", ".markdown"} else "txt"
    yield LoadedDocument(
        content=text,
        metadata=make_metadata(file_type),
    )


def load_document(
    path: str | Path,
    settings: Settings | None = None,
    security_metadata: DocumentSecurityMetadata | None = None,
) -> list[LoadedDocument]:
    """Compatibility API returning all loaded pages/documents as a list."""

    return list(
        iter_loaded_documents(
            path,
            settings=settings,
            security_metadata=security_metadata,
        )
    )
