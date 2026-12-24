import pytest

from app.core.config import Settings
from app.ingestion.loader import (
    DocumentLoadError,
    LoadedDocument,
    iter_loaded_documents,
    load_document,
)


@pytest.fixture
def settings():
    return Settings(
        _env_file=None,
        max_upload_size_mb=1,
    )


def test_load_txt_document(tmp_path, settings):
    path = tmp_path / "policy.txt"
    path.write_text("Company information security policy.", encoding="utf-8")

    documents = load_document(path, settings)

    assert len(documents) == 1
    assert documents[0].content == "Company information security policy."
    assert documents[0].metadata["source"] == "policy.txt"
    assert documents[0].metadata["file_type"] == "txt"
    assert len(documents[0].metadata["document_id"]) == 64
    assert "page_number" not in documents[0].metadata


def test_load_markdown_document(tmp_path, settings):
    path = tmp_path / "handbook.md"
    path.write_text("# Employee Handbook\n\nLeave policy.", encoding="utf-8")

    documents = load_document(path, settings)

    assert len(documents) == 1
    assert documents[0].content.startswith("# Employee Handbook")
    assert documents[0].metadata["file_type"] == "markdown"


def test_load_markdown_extension_variant(tmp_path, settings):
    path = tmp_path / "handbook.markdown"
    path.write_text("# Handbook", encoding="utf-8")

    documents = load_document(path, settings)

    assert documents[0].metadata["file_type"] == "markdown"


def test_utf8_bom_is_supported(tmp_path, settings):
    path = tmp_path / "notes.txt"
    path.write_text("UTF-8 content", encoding="utf-8-sig")

    documents = load_document(path, settings)

    assert documents[0].content == "UTF-8 content"


def test_missing_document_is_rejected(tmp_path, settings):
    with pytest.raises(DocumentLoadError, match="does not exist"):
        load_document(tmp_path / "missing.txt", settings)


def test_unsupported_extension_is_rejected(tmp_path, settings):
    path = tmp_path / "malware.exe"
    path.write_bytes(b"not a supported document")

    with pytest.raises(DocumentLoadError, match="Unsupported"):
        load_document(path, settings)


def test_empty_document_is_rejected(tmp_path, settings):
    path = tmp_path / "empty.txt"
    path.write_bytes(b"")

    with pytest.raises(DocumentLoadError, match="empty"):
        load_document(path, settings)


def test_oversized_document_is_rejected(tmp_path, settings):
    path = tmp_path / "large.txt"
    path.write_bytes(b"A" * (1024 * 1024 + 1))

    with pytest.raises(DocumentLoadError, match="exceeds"):
        load_document(path, settings)


def test_invalid_utf8_is_rejected(tmp_path, settings):
    path = tmp_path / "invalid.txt"
    path.write_bytes(b"\xff\xfe\xfa")

    with pytest.raises(DocumentLoadError, match="UTF-8"):
        load_document(path, settings)


def test_whitespace_only_document_is_rejected(tmp_path, settings):
    path = tmp_path / "blank.md"
    path.write_text("   \n\t  ", encoding="utf-8")

    with pytest.raises(DocumentLoadError, match="no extractable text"):
        load_document(path, settings)


def test_pdf_page_metadata_is_preserved(
    tmp_path,
    settings,
    monkeypatch,
):
    import app.ingestion.loader as loader_module

    path = tmp_path / "manual.pdf"
    path.write_bytes(b"%PDF-test-content")

    class FakePage:
        def __init__(self, content):
            self.content = content

        def extract_text(self):
            return self.content

    class FakeReader:
        is_encrypted = False

        def __init__(self, stream, strict=True):
            self.pages = [
                FakePage("First page content"),
                FakePage("   "),
                FakePage("Third page content"),
            ]

    monkeypatch.setattr(loader_module, "PdfReader", FakeReader)

    documents = load_document(path, settings)

    assert len(documents) == 2
    assert documents[0].content == "First page content"
    assert documents[0].metadata["page_number"] == 1
    assert documents[1].content == "Third page content"
    assert documents[1].metadata["page_number"] == 3
    assert documents[0].metadata["document_id"] == (documents[1].metadata["document_id"])


def test_malformed_pdf_is_rejected(tmp_path, settings):
    path = tmp_path / "broken.pdf"
    path.write_bytes(b"not a valid PDF")

    with pytest.raises(DocumentLoadError):
        load_document(path, settings)


def test_document_record_is_immutable():
    document = LoadedDocument(
        content="Example",
        metadata={"source": "example.txt"},
    )

    assert document.content == "Example"

    with pytest.raises(AttributeError):
        document.content = "Changed"


def test_pdf_pages_are_extracted_lazily(tmp_path, settings, monkeypatch):
    import app.ingestion.loader as loader_module

    path = tmp_path / "lazy.pdf"
    path.write_bytes(b"%PDF-lazy-test")

    extracted = []

    class FakePage:
        def __init__(self, number):
            self.number = number

        def extract_text(self):
            extracted.append(self.number)
            return f"Page {self.number} content"

    class FakeReader:
        is_encrypted = False

        def __init__(self, stream, strict=True):
            self.pages = [FakePage(number) for number in range(1, 6)]

    monkeypatch.setattr(loader_module, "PdfReader", FakeReader)

    documents = iter_loaded_documents(path, settings)

    assert extracted == []
    first = next(documents)
    assert first.metadata["page_number"] == 1
    assert extracted == [1]

    second = next(documents)
    assert second.metadata["page_number"] == 2
    assert extracted == [1, 2]
