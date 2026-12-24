"""Regression tests for PDF resource limits."""

import pytest

from app.core.config import Settings
from app.ingestion import loader
from app.ingestion.loader import DocumentLoadError


class FakePage:
    extraction_count = 0

    def __init__(self, text):
        self.text = text

    def extract_text(self):
        type(self).extraction_count += 1
        return self.text


class FakeReader:
    pages = []

    def __init__(self, stream, strict=True):
        self.pages = list(type(self).pages)
        self.is_encrypted = False


def make_settings(tmp_path, **overrides):
    values = {
        "chroma_persist_directory": tmp_path / "chroma",
        "pdf_max_pages": 2,
        "pdf_max_page_chars": 1000,
        "pdf_max_extracted_chars": 1000,
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


def make_pdf_file(tmp_path):
    path = tmp_path / "sample.pdf"
    path.write_bytes(b"%PDF-fake-test-content")
    return path


def test_pdf_page_count_limit_is_enforced(tmp_path, monkeypatch):
    FakePage.extraction_count = 0
    FakeReader.pages = [FakePage("one"), FakePage("two"), FakePage("three")]
    monkeypatch.setattr(loader, "PdfReader", FakeReader)

    with pytest.raises(DocumentLoadError, match="page limit"):
        loader.load_document(
            make_pdf_file(tmp_path),
            settings=make_settings(tmp_path),
        )


def test_pdf_per_page_extraction_limit_is_enforced(tmp_path, monkeypatch):
    FakePage.extraction_count = 0
    FakeReader.pages = [FakePage("x" * 1001)]
    monkeypatch.setattr(loader, "PdfReader", FakeReader)

    with pytest.raises(DocumentLoadError, match="page exceeds"):
        loader.load_document(
            make_pdf_file(tmp_path),
            settings=make_settings(tmp_path),
        )


def test_pdf_total_extraction_limit_is_enforced(tmp_path, monkeypatch):
    FakePage.extraction_count = 0
    FakeReader.pages = [
        FakePage("x" * 600),
        FakePage("y" * 600),
        FakePage("z" * 100),
    ]
    monkeypatch.setattr(loader, "PdfReader", FakeReader)

    with pytest.raises(DocumentLoadError, match="total extraction"):
        loader.load_document(
            make_pdf_file(tmp_path),
            settings=make_settings(tmp_path, pdf_max_pages=10),
        )


def test_pdf_page_limit_rejects_before_extracting_any_page(tmp_path, monkeypatch):
    FakePage.extraction_count = 0
    FakeReader.pages = [
        FakePage("one"),
        FakePage("two"),
        FakePage("three"),
    ]
    monkeypatch.setattr(loader, "PdfReader", FakeReader)

    with pytest.raises(DocumentLoadError, match="page limit"):
        loader.load_document(
            make_pdf_file(tmp_path),
            settings=make_settings(tmp_path),
        )

    assert FakePage.extraction_count == 0


def test_pdf_total_limit_stops_before_extracting_next_page(tmp_path, monkeypatch):
    FakePage.extraction_count = 0
    FakeReader.pages = [
        FakePage("a" * 600),
        FakePage("b" * 600),
        FakePage("must not be extracted"),
    ]
    monkeypatch.setattr(loader, "PdfReader", FakeReader)

    with pytest.raises(DocumentLoadError, match="total extraction"):
        loader.load_document(
            make_pdf_file(tmp_path),
            settings=make_settings(tmp_path, pdf_max_pages=10),
        )

    assert FakePage.extraction_count == 2
