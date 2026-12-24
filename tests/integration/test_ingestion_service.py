"""Integration tests for the document ingestion service."""

from pathlib import Path

import pytest

from app.core.config import Settings
from app.ingestion.loader import DocumentLoadError
from app.ingestion.security import (
    DocumentClassification,
    DocumentSecurityMetadata,
)
from app.retrieval.chroma_store import ChromaVectorStore
from app.security.authorization import UserPrincipal
from app.services.ingestion_service import (
    DocumentIngestionService,
)

DIMENSION = 2048


class FakeEmbeddings:
    """Deterministic local embeddings for integration tests."""

    observed_batch_sizes: list[int] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.observed_batch_sizes.append(len(texts))
        return [self._vector() for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector()

    @staticmethod
    def _vector() -> list[float]:
        return [1.0] + [0.0] * (DIMENSION - 1)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        chroma_persist_directory=tmp_path / "chroma",
        chroma_collection_name="ingestion_integration",
        embedding_dimension=DIMENSION,
        chunk_size=300,
        chunk_overlap=40,
    )


@pytest.fixture
def store(settings: Settings) -> ChromaVectorStore:
    return ChromaVectorStore(
        embedding_provider=FakeEmbeddings(),
        settings=settings,
    )


@pytest.fixture
def service(
    store: ChromaVectorStore,
    settings: Settings,
) -> DocumentIngestionService:
    return DocumentIngestionService(
        vector_store=store,
        settings=settings,
    )


@pytest.fixture
def security_metadata() -> DocumentSecurityMetadata:
    return DocumentSecurityMetadata(
        classification=DocumentClassification.INTERNAL,
        owner_id="owner-1",
        department="engineering",
        allowed_roles=("knowledge-reader",),
    )


def test_ingests_text_document_and_persists_chunks(
    tmp_path: Path,
    service: DocumentIngestionService,
    store: ChromaVectorStore,
    security_metadata: DocumentSecurityMetadata,
) -> None:
    document = tmp_path / "engineering.txt"
    document.write_text(
        "Enterprise knowledge retrieval test. " * 40,
        encoding="utf-8",
    )

    result = service.ingest_file(
        document,
        security_metadata=security_metadata,
    )

    assert result.document_id
    assert result.file_type == "txt"
    assert result.pages_processed == 0
    assert result.chunks_created > 0
    assert store.count() == result.chunks_created


def test_ingests_markdown_document(
    tmp_path: Path,
    service: DocumentIngestionService,
    security_metadata: DocumentSecurityMetadata,
) -> None:
    document = tmp_path / "knowledge.md"
    document.write_text(
        "# Engineering Knowledge\n\nThis document describes the internal engineering platform.",
        encoding="utf-8",
    )

    result = service.ingest_file(
        document,
        security_metadata=security_metadata,
    )

    assert result.file_type in {"md", "markdown"}
    assert result.chunks_created >= 1


def test_preserves_document_security_during_retrieval(
    tmp_path: Path,
    service: DocumentIngestionService,
    store: ChromaVectorStore,
    security_metadata: DocumentSecurityMetadata,
) -> None:
    document = tmp_path / "secured.txt"
    document.write_text(
        "Internal engineering access policy information.",
        encoding="utf-8",
    )

    service.ingest_file(
        document,
        security_metadata=security_metadata,
    )

    authorized = store.search(
        "engineering access policy",
        UserPrincipal(
            user_id="reader-1",
            roles=("knowledge-reader",),
        ),
    )

    unauthorized = store.search(
        "engineering access policy",
        UserPrincipal(
            user_id="outsider-1",
            roles=("sales",),
        ),
    )

    assert authorized
    assert unauthorized == []


def test_rejects_missing_security_metadata(
    tmp_path: Path,
    service: DocumentIngestionService,
) -> None:
    document = tmp_path / "missing-policy.txt"
    document.write_text("Test document.", encoding="utf-8")

    with pytest.raises(TypeError):
        service.ingest_file(document)  # type: ignore[call-arg]


def test_rejects_invalid_security_metadata(
    tmp_path: Path,
    service: DocumentIngestionService,
) -> None:
    document = tmp_path / "invalid-policy.txt"
    document.write_text("Test document.", encoding="utf-8")

    with pytest.raises(ValueError, match="Explicit"):
        service.ingest_file(
            document,
            security_metadata=None,  # type: ignore[arg-type]
        )


def test_rejects_unsupported_file(
    tmp_path: Path,
    service: DocumentIngestionService,
    security_metadata: DocumentSecurityMetadata,
) -> None:
    document = tmp_path / "unsupported.docx"
    document.write_text("Unsupported document.", encoding="utf-8")

    with pytest.raises(ValueError):
        service.ingest_file(
            document,
            security_metadata=security_metadata,
        )


def test_rejects_missing_file(
    tmp_path: Path,
    service: DocumentIngestionService,
    security_metadata: DocumentSecurityMetadata,
) -> None:
    with pytest.raises(ValueError):
        service.ingest_file(
            tmp_path / "missing.txt",
            security_metadata=security_metadata,
        )


def test_ingestion_result_contains_deterministic_chunk_ids(
    tmp_path: Path,
    service: DocumentIngestionService,
    security_metadata: DocumentSecurityMetadata,
) -> None:
    document = tmp_path / "repeatable.txt"
    document.write_text(
        "Deterministic ingestion test content. " * 20,
        encoding="utf-8",
    )

    first = service.ingest_file(
        document,
        security_metadata=security_metadata,
    )

    second = service.ingest_file(
        document,
        security_metadata=security_metadata,
    )

    assert first.document_id == second.document_id
    assert first.chunks_created == second.chunks_created

    stored = service.vector_store.collection.get(
        where={"document_id": first.document_id},
        include=["metadatas"],
    )
    assert stored["ids"]
    assert len(stored["ids"]) == first.chunks_created
    assert len(set(stored["ids"])) == first.chunks_created


def test_large_multipage_pdf_ingestion_uses_bounded_batches(
    tmp_path: Path,
    service: DocumentIngestionService,
    store: ChromaVectorStore,
    security_metadata: DocumentSecurityMetadata,
    settings: Settings,
    monkeypatch,
) -> None:
    import app.ingestion.loader as loader_module

    FakeEmbeddings.observed_batch_sizes.clear()
    page_count = 120
    document = tmp_path / "large-manual.pdf"
    document.write_bytes(b"%PDF-large-integration-test")

    class FakePage:
        def __init__(self, number: int) -> None:
            self.number = number

        def extract_text(self) -> str:
            return f"Page {self.number} engineering procedures. " + (
                f"Procedure details for page {self.number}. " * 20
            )

    class FakeReader:
        is_encrypted = False

        def __init__(self, stream, strict=True) -> None:
            self.pages = [FakePage(number) for number in range(1, page_count + 1)]

    monkeypatch.setattr(loader_module, "PdfReader", FakeReader)

    bounded_settings = settings.model_copy(
        update={
            "ingestion_batch_size": 16,
            "pdf_max_pages": 200,
            "pdf_max_page_chars": 2000,
            "pdf_max_extracted_chars": 200000,
        }
    )
    service.settings = bounded_settings
    store.settings = bounded_settings

    result = service.ingest_file(
        document,
        security_metadata=security_metadata,
    )

    assert result.pages_processed == page_count
    assert result.chunks_created > page_count
    assert store.count() == result.chunks_created

    stored = store.collection.get(
        where={"document_id": result.document_id},
        include=["metadatas"],
    )
    assert len(stored["ids"]) == result.chunks_created
    assert len(set(stored["ids"])) == result.chunks_created

    assert FakeEmbeddings.observed_batch_sizes
    assert max(FakeEmbeddings.observed_batch_sizes) <= 16


def test_ingests_real_120_page_pdf(
    tmp_path: Path,
    service: DocumentIngestionService,
    store: ChromaVectorStore,
    security_metadata: DocumentSecurityMetadata,
    settings: Settings,
) -> None:
    from pypdf import PdfWriter

    page_count = 120
    document = tmp_path / "real-large-manual.pdf"
    # Generate searchable pages using minimal PDF content streams.
    # The parser must extract text from every real PDF page.
    writer = PdfWriter()
    for number in range(1, page_count + 1):
        page = writer.add_blank_page(width=612, height=792)
        content = (f"BT /F1 12 Tf 50 700 Td (Engineering procedure page {number}) Tj ET").encode(
            "ascii"
        )
        from pypdf.generic import (
            DecodedStreamObject,
            DictionaryObject,
            NameObject,
        )

        stream = DecodedStreamObject()
        stream.set_data(content)
        font = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        font_ref = writer._add_object(font)
        resources = DictionaryObject(
            {
                NameObject("/Font"): DictionaryObject(
                    {
                        NameObject("/F1"): font_ref,
                    }
                )
            }
        )
        page[NameObject("/Resources")] = resources
        page[NameObject("/Contents")] = writer._add_object(stream)

    with document.open("wb") as output:
        writer.write(output)

    FakeEmbeddings.observed_batch_sizes.clear()
    bounded_settings = settings.model_copy(
        update={
            "ingestion_batch_size": 16,
            "pdf_max_pages": 200,
            "pdf_max_page_chars": 2000,
            "pdf_max_extracted_chars": 200000,
        }
    )
    service.settings = bounded_settings
    store.settings = bounded_settings

    result = service.ingest_file(
        document,
        security_metadata=security_metadata,
    )

    assert result.file_type == "pdf"
    assert result.pages_processed == page_count
    assert result.chunks_created == page_count
    assert store.count() == page_count
    assert FakeEmbeddings.observed_batch_sizes
    assert max(FakeEmbeddings.observed_batch_sizes) <= 16


def test_pdf_ingestion_rolls_back_chunks_after_late_page_failure(
    tmp_path: Path,
    service: DocumentIngestionService,
    store: ChromaVectorStore,
    security_metadata: DocumentSecurityMetadata,
    settings: Settings,
    monkeypatch,
) -> None:
    import app.ingestion.loader as loader_module

    document = tmp_path / "partial-failure.pdf"
    document.write_bytes(b"%PDF-partial-failure-test")

    class GoodPage:
        def extract_text(self) -> str:
            return "Engineering recovery procedure. " * 30

    class FailingPage:
        def extract_text(self) -> str:
            raise RuntimeError("simulated page extraction failure")

    class FakeReader:
        is_encrypted = False

        def __init__(self, stream, strict=True) -> None:
            self.pages = [GoodPage(), FailingPage()]

    monkeypatch.setattr(loader_module, "PdfReader", FakeReader)

    bounded_settings = settings.model_copy(
        update={
            "ingestion_batch_size": 1,
            "pdf_max_pages": 10,
            "pdf_max_page_chars": 2000,
            "pdf_max_extracted_chars": 10000,
        }
    )
    service.settings = bounded_settings
    store.settings = bounded_settings

    with pytest.raises(DocumentLoadError, match="Unable to extract PDF page 2"):
        service.ingest_file(
            document,
            security_metadata=security_metadata,
        )

    assert store.count() == 0
