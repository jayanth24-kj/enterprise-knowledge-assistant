import pytest

from app.core.config import Settings
from app.ingestion.chunker import (
    _split_text,
    chunk_documents,
    iter_document_chunks,
)
from app.ingestion.loader import LoadedDocument


@pytest.fixture
def settings():
    return Settings(
        _env_file=None,
        chunk_size=100,
        chunk_overlap=20,
    )


def make_document(content, metadata=None):
    return LoadedDocument(
        content=content,
        metadata=metadata
        or {
            "document_id": "document-123",
            "source": "handbook.pdf",
            "file_type": "pdf",
            "page_number": 4,
        },
    )


def test_short_document_produces_one_chunk(settings):
    document = make_document("Short document content.")

    chunks = chunk_documents([document], settings)

    assert len(chunks) == 1
    assert chunks[0].content == "Short document content."
    assert chunks[0].metadata["chunk_index"] == 0
    assert chunks[0].metadata["chunk_count"] == 1


def test_long_document_is_split_within_size(settings):
    content = " ".join(f"Sentence number {i}." for i in range(40))
    chunks = chunk_documents([make_document(content)], settings)

    assert len(chunks) > 1
    assert all(len(chunk.content) <= 100 for chunk in chunks)


def test_chunk_overlap_preserves_context(settings):
    content = "A" * 250
    chunks = chunk_documents([make_document(content)], settings)

    assert len(chunks) > 1

    for previous, current in zip(chunks, chunks[1:], strict=False):
        assert previous.content[-20:] == current.content[:20]


def test_pdf_page_metadata_is_preserved(settings):
    document = make_document("A " * 250)

    chunks = chunk_documents([document], settings)

    assert len(chunks) > 1
    assert all(chunk.metadata["page_number"] == 4 for chunk in chunks)
    assert all(chunk.metadata["source"] == "handbook.pdf" for chunk in chunks)
    assert all(chunk.metadata["document_id"] == "document-123" for chunk in chunks)


def test_chunk_indexes_are_sequential(settings):
    document = make_document("A " * 250)

    chunks = chunk_documents([document], settings)

    assert [chunk.metadata["chunk_index"] for chunk in chunks] == list(range(len(chunks)))


def test_chunk_ids_are_deterministic(settings):
    document = make_document("A " * 250)

    first = chunk_documents([document], settings)
    second = chunk_documents([document], settings)

    assert [item.metadata["chunk_id"] for item in first] == [
        item.metadata["chunk_id"] for item in second
    ]


def test_different_documents_have_different_chunk_ids(settings):
    first = make_document("Same content")
    second = make_document(
        "Same content",
        {
            "document_id": "document-456",
            "source": "another.txt",
            "file_type": "txt",
        },
    )

    first_chunk = chunk_documents([first], settings)[0]
    second_chunk = chunk_documents([second], settings)[0]

    assert first_chunk.metadata["chunk_id"] != second_chunk.metadata["chunk_id"]


def test_multiple_documents_are_processed(settings):
    documents = [
        make_document("First document"),
        make_document(
            "Second document",
            {
                "document_id": "document-456",
                "source": "second.md",
                "file_type": "markdown",
            },
        ),
    ]

    chunks = chunk_documents(documents, settings)

    assert len(chunks) == 2
    assert chunks[0].metadata["source"] == "handbook.pdf"
    assert chunks[1].metadata["source"] == "second.md"


def test_empty_documents_are_skipped(settings):
    chunks = chunk_documents([make_document("   ")], settings)

    assert chunks == []


def test_invalid_overlap_is_rejected():
    settings = Settings(
        _env_file=None,
        chunk_size=100,
        chunk_overlap=20,
    )

    with pytest.raises(ValueError, match="smaller"):
        chunk_documents(
            [make_document("Some content")],
            settings.model_copy(update={"chunk_overlap": 100}),
        )


def test_chunk_metadata_does_not_mutate_source(settings):
    document = make_document("A " * 250)
    original_metadata = dict(document.metadata)

    chunk_documents([document], settings)

    assert document.metadata == original_metadata


def test_empty_input_returns_empty_list(settings):
    assert chunk_documents([], settings) == []


def test_split_text_handles_exact_size():
    content = "A" * 100

    assert _split_text(content, 100, 20) == [content]


def test_chunker_prefers_paragraph_boundaries(settings):
    content = ("A" * 60) + "\n\n" + ("B" * 70)

    chunks = chunk_documents([make_document(content)], settings)

    assert len(chunks) >= 2
    assert chunks[0].content == "A" * 60
    assert all(len(chunk.content) <= settings.chunk_size for chunk in chunks)


def test_large_document_chunking_preserves_metadata_and_limits(settings):
    content = "0123456789 " * 25000
    document = make_document(content)

    chunks = list(iter_document_chunks(iter([document]), settings))

    assert len(chunks) > 1000
    assert all(0 < len(chunk.content) <= settings.chunk_size for chunk in chunks)
    assert all(chunk.metadata["chunk_count"] == len(chunks) for chunk in chunks)
    assert [chunk.metadata["chunk_index"] for chunk in chunks] == list(range(len(chunks)))
    assert all(chunk.metadata["document_id"] == "document-123" for chunk in chunks)


def test_incremental_chunk_iterator_matches_compatibility_api(settings):
    document = make_document("A " * 250)

    expected = chunk_documents([document], settings)
    actual = list(iter_document_chunks(iter([document]), settings))

    assert [item.content for item in actual] == [item.content for item in expected]
    assert [item.metadata["chunk_id"] for item in actual] == [
        item.metadata["chunk_id"] for item in expected
    ]
    assert all(item.metadata["chunk_count"] == len(actual) for item in actual)


def test_incremental_chunk_iterator_is_lazy(settings):
    document = make_document("A " * 250)

    result = iter_document_chunks(iter([document]), settings)

    assert iter(result) is result
    assert next(result).metadata["chunk_index"] == 0


def test_incremental_chunk_iterator_accepts_multiple_source_documents(settings):
    documents = (make_document(f"Document {index}") for index in range(3))

    chunks = list(iter_document_chunks(documents, settings))

    assert len(chunks) == 3
    assert [item.content for item in chunks] == [
        "Document 0",
        "Document 1",
        "Document 2",
    ]


def test_orphaned_trailing_heading_propagates_to_next_page_same_document():
    page_settings = Settings(_env_file=None, chunk_size=500, chunk_overlap=50)
    page_1 = make_document(
        "Introductory clause text.\n(3) ACCOUNT MANAGEMENT | DISABLE ACCOUNTS",
        {
            "document_id": "doc-policy",
            "source": "policy.pdf",
            "file_type": "pdf",
            "page_number": 47,
        },
    )
    page_2 = make_document(
        "(a) Have expired;\n(b) Are no longer associated with a user;",
        {
            "document_id": "doc-policy",
            "source": "policy.pdf",
            "file_type": "pdf",
            "page_number": 48,
        },
    )
    other_doc = make_document(
        "(a) Completely unrelated document.",
        {
            "document_id": "doc-other",
            "source": "other.pdf",
            "file_type": "pdf",
            "page_number": 1,
        },
    )

    chunks = list(iter_document_chunks([page_1, page_2, other_doc], page_settings))
    assert len(chunks) == 3
    assert "(3) ACCOUNT MANAGEMENT | DISABLE ACCOUNTS" in chunks[1].content
    assert "(a) Have expired;" in chunks[1].content
    assert "(3) ACCOUNT MANAGEMENT | DISABLE ACCOUNTS" not in chunks[2].content


def test_orphaned_heading_does_not_prepend_when_next_page_starts_new_heading():
    page_settings = Settings(_env_file=None, chunk_size=500, chunk_overlap=50)
    page_1 = make_document(
        "Summary paragraph.\n4.2 Data Retention Policy",
        {
            "document_id": "doc-policy",
            "source": "policy.pdf",
            "file_type": "pdf",
            "page_number": 1,
        },
    )
    page_2 = make_document(
        "4.3 Access Review Policy\nReviews occur quarterly.",
        {
            "document_id": "doc-policy",
            "source": "policy.pdf",
            "file_type": "pdf",
            "page_number": 2,
        },
    )

    chunks = list(iter_document_chunks([page_1, page_2], page_settings))
    assert "4.2 Data Retention Policy" not in chunks[1].content
    assert chunks[1].content.startswith("4.3 Access Review Policy")
