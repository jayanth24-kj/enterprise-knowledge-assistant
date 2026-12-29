"""Tests for persistent ChromaDB storage and secure retrieval."""

import logging
from threading import Event

import pytest

from app.core.config import Settings
from app.ingestion.chunker import DocumentChunk
from app.ingestion.security import DocumentSecurityMetadata
from app.retrieval.chroma_store import (
    ChromaVectorStore,
    IngestionCancelledError,
    VectorStoreError,
)
from app.security.authorization import UserPrincipal

DIMENSION = 2048


class FakeEmbeddings:
    """Deterministic synthetic embeddings; no external network calls."""

    def embed_documents(self, texts):
        return [[1.0] + [0.0] * (DIMENSION - 1) for _ in texts]

    def embed_query(self, text):
        return [1.0] + [0.0] * (DIMENSION - 1)


def make_settings(tmp_path, **overrides):
    values = {
        "chroma_persist_directory": tmp_path / "chroma",
        "chroma_collection_name": "test_documents",
        "embedding_dimension": DIMENSION,
        "relevance_threshold": 0.50,
        "retrieval_top_k": 5,
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


def make_chunk(
    chunk_id="chunk-1",
    document_id="document-1",
    owner_id="alice",
    classification="internal",
    roles=("reader",),
    configured=True,
    content="Enterprise access policy information.",
):
    security = DocumentSecurityMetadata(
        classification=classification,
        owner_id=owner_id,
        department="engineering",
        allowed_roles=roles,
    )

    metadata = {
        "document_id": document_id,
        "source": "policy.md",
        "file_type": "md",
        "chunk_id": chunk_id,
        "chunk_index": 0,
        "chunk_count": 1,
        "chunk_size": len(content),
        **security.to_metadata(policy_configured=configured),
    }

    return DocumentChunk(content=content, metadata=metadata)


@pytest.fixture
def store(tmp_path):
    return ChromaVectorStore(
        embedding_provider=FakeEmbeddings(),
        settings=make_settings(tmp_path),
    )


def test_initial_collection_is_empty(store):
    assert store.count() == 0


def test_add_chunk_persists_vector(store):
    result = store.add_chunks([make_chunk()])
    assert result == 1
    assert store.count() == 1


def test_empty_batch_does_not_change_collection(store):
    assert store.add_chunks([]) == 0
    assert store.count() == 0


def test_duplicate_ingestion_is_idempotent(store):
    chunk = make_chunk()
    assert store.add_chunks([chunk]) == 1
    assert store.add_chunks([chunk]) == 1
    assert store.count() == 1


def test_duplicate_chunk_cannot_overwrite_another_users_metadata(store):
    original = make_chunk(
        chunk_id="shared-chunk",
        owner_id="alice",
    )
    conflicting = make_chunk(
        chunk_id="shared-chunk",
        owner_id="bob",
    )

    assert store.add_chunks([original]) == 1

    with pytest.raises(
        VectorStoreError,
        match="conflicting content or metadata",
    ):
        store.add_chunks([conflicting])

    stored = store.collection.get(
        ids=["shared-chunk"],
        include=["documents", "metadatas"],
    )

    assert stored["ids"] == ["shared-chunk"]
    assert stored["metadatas"][0]["owner_id"] == "alice"
    assert stored["documents"][0] == original.content
    assert store.count() == 1


def test_unconfigured_policy_is_rejected(store):
    with pytest.raises(VectorStoreError, match="not configured"):
        store.add_chunks([make_chunk(configured=False)])

    assert store.count() == 0


def test_missing_security_metadata_is_rejected(store):
    chunk = make_chunk()
    metadata = dict(chunk.metadata)
    metadata.pop("allowed_roles")

    invalid = DocumentChunk(content=chunk.content, metadata=metadata)

    with pytest.raises(VectorStoreError, match="security metadata"):
        store.add_chunks([invalid])


def test_invalid_embedding_dimension_is_rejected(tmp_path):
    class WrongDimension:
        def embed_documents(self, texts):
            return [[1.0, 2.0] for _ in texts]

        def embed_query(self, text):
            return [1.0, 2.0]

    vector_store = ChromaVectorStore(
        embedding_provider=WrongDimension(),
        settings=make_settings(tmp_path),
    )

    with pytest.raises(VectorStoreError, match="dimension"):
        vector_store.add_chunks([make_chunk()])


def test_owner_can_retrieve_document(store):
    store.add_chunks([make_chunk()])

    results = store.search(
        "access policy",
        UserPrincipal(user_id="alice"),
    )

    assert len(results) == 1
    assert results[0].content == "Enterprise access policy information."


def test_matching_role_can_retrieve_document(store):
    store.add_chunks([make_chunk()])

    results = store.search(
        "access policy",
        UserPrincipal(user_id="bob", roles=("reader",)),
    )

    assert len(results) == 1


def test_unrelated_user_cannot_retrieve_document(store):
    store.add_chunks([make_chunk()])

    results = store.search(
        "access policy",
        UserPrincipal(user_id="mallory", roles=("guest",)),
    )

    assert results == []


def test_unauthenticated_user_cannot_retrieve_document(store):
    store.add_chunks([make_chunk()])

    results = store.search(
        "access policy",
        UserPrincipal(user_id="alice", is_authenticated=False),
    )

    assert results == []


def test_public_document_requires_explicit_policy(store):
    store.add_chunks(
        [
            make_chunk(
                classification="public",
                owner_id="",
                roles=(),
            )
        ]
    )

    results = store.search(
        "access policy",
        UserPrincipal(user_id="visitor"),
    )

    assert len(results) == 1


def test_invalid_query_is_rejected(store):
    with pytest.raises(VectorStoreError, match="query"):
        store.search("   ", UserPrincipal(user_id="alice"))


def test_invalid_top_k_is_rejected(store):
    with pytest.raises(VectorStoreError, match="top_k"):
        store.search(
            "access policy",
            UserPrincipal(user_id="alice"),
            top_k=0,
        )


def test_search_respects_top_k(store):
    chunks = [
        make_chunk(
            chunk_id=f"chunk-{index}",
            content=f"Policy document number {index}.",
        )
        for index in range(3)
    ]

    store.add_chunks(chunks)

    results = store.search(
        "policy document",
        UserPrincipal(user_id="alice"),
        top_k=2,
    )

    assert len(results) == 2


def test_search_returns_relevance_score(store):
    store.add_chunks([make_chunk()])

    results = store.search(
        "access policy",
        UserPrincipal(user_id="alice"),
    )

    assert results[0].relevance_score >= 0.50
    assert 0.0 <= results[0].relevance_score <= 1.0


def test_persistent_data_survives_store_recreation(tmp_path):
    settings = make_settings(tmp_path)

    first = ChromaVectorStore(FakeEmbeddings(), settings=settings)
    first.add_chunks([make_chunk()])

    second = ChromaVectorStore(FakeEmbeddings(), settings=settings)

    assert second.count() == 1

    results = second.search(
        "access policy",
        UserPrincipal(user_id="alice"),
    )

    assert len(results) == 1
    assert results[0].metadata["document_id"] == "document-1"


def test_malformed_role_policy_fails_closed_at_retrieval(store):
    chunk = make_chunk()
    metadata = dict(chunk.metadata)
    metadata["allowed_roles"] = "not-valid-json"

    # Insert a deliberately malformed policy directly to simulate corrupted
    # or externally modified vector-store metadata.
    store.collection.upsert(
        ids=[metadata["chunk_id"]],
        embeddings=[FakeEmbeddings().embed_query("test")],
        documents=["Sensitive content."],
        metadatas=[metadata],
    )

    results = store.search(
        "sensitive content",
        UserPrincipal(user_id="alice"),
    )

    assert results == []


@pytest.mark.parametrize("missing_key", ["document_id", "chunk_id"])
def test_search_rejects_missing_evidence_identity_metadata(store, missing_key):
    chunk = make_chunk()
    metadata = dict(chunk.metadata)
    metadata.pop(missing_key)

    store.collection.upsert(
        ids=[chunk.metadata["chunk_id"]],
        embeddings=[FakeEmbeddings().embed_query("test")],
        documents=[chunk.content],
        metadatas=[metadata],
    )

    results = store.search(
        "enterprise access policy",
        UserPrincipal(user_id="alice"),
    )

    assert results == []


def test_search_rejects_chunk_metadata_that_disagrees_with_chroma_id(store):
    chunk = make_chunk()
    store.collection.upsert(
        ids=["different-stored-id"],
        embeddings=[FakeEmbeddings().embed_query("test")],
        documents=[chunk.content],
        metadatas=[dict(chunk.metadata)],
    )

    results = store.search(
        "enterprise access policy",
        UserPrincipal(user_id="alice"),
    )

    assert results == []


def test_search_omits_invalid_optional_metadata_without_dropping_evidence(store):
    chunk = make_chunk()
    metadata = dict(chunk.metadata)
    metadata["page_number"] = 0
    metadata["source"] = 42

    store.collection.upsert(
        ids=[chunk.metadata["chunk_id"]],
        embeddings=[FakeEmbeddings().embed_query("test")],
        documents=[chunk.content],
        metadatas=[metadata],
    )

    results = store.search(
        "enterprise access policy",
        UserPrincipal(user_id="alice"),
    )

    assert len(results) == 1
    assert "page_number" not in results[0].metadata
    assert "source" not in results[0].metadata


def test_search_accepts_absent_optional_source_and_page_metadata(store):
    chunk = make_chunk()
    metadata = dict(chunk.metadata)
    metadata.pop("source")

    store.add_chunks([DocumentChunk(content=chunk.content, metadata=metadata)])

    results = store.search(
        "enterprise access policy",
        UserPrincipal(user_id="alice"),
    )

    assert len(results) == 1
    assert "source" not in results[0].metadata
    assert "page_number" not in results[0].metadata


@pytest.mark.parametrize("page_number", [0, -1, True, "1"])
def test_add_chunks_rejects_invalid_page_number(store, page_number):
    chunk = make_chunk()
    metadata = dict(chunk.metadata)
    metadata["page_number"] = page_number

    with pytest.raises(VectorStoreError, match="Invalid page number"):
        store.add_chunks([DocumentChunk(content=chunk.content, metadata=metadata)])


def test_two_users_cannot_retrieve_each_others_private_documents(store):
    """Private documents remain isolated between users in one collection."""
    store.add_chunks(
        [
            make_chunk(
                chunk_id="alice-private",
                document_id="alice-document",
                owner_id="alice",
                roles=(),
                content="Alice confidential project information.",
            ),
            make_chunk(
                chunk_id="bob-private",
                document_id="bob-document",
                owner_id="bob",
                roles=(),
                content="Bob confidential project information.",
            ),
        ]
    )

    alice_results = store.search(
        "confidential project information",
        UserPrincipal(user_id="alice"),
    )
    bob_results = store.search(
        "confidential project information",
        UserPrincipal(user_id="bob"),
    )

    assert {item.metadata["document_id"] for item in alice_results} == {"alice-document"}
    assert {item.metadata["document_id"] for item in bob_results} == {"bob-document"}


def test_role_metadata_is_indexed_for_chroma_prefilter():
    import hashlib

    metadata = DocumentSecurityMetadata(
        classification="internal",
        owner_id="alice",
        allowed_roles=("Knowledge-Reader", "finance_analyst"),
    ).to_metadata()

    expected_key = "allowed_role_" + hashlib.sha256(b"knowledge-reader").hexdigest()[:24]

    assert metadata[expected_key] is True
    assert metadata["access_policy_configured"] is True


def test_search_uses_bounded_authorization_prefilter(store, monkeypatch):
    store.add_chunks(
        [
            make_chunk(
                chunk_id="role-filter-test",
                owner_id="alice",
                roles=("reader",),
            )
        ]
    )

    original_query = store.collection.query
    captured = {}

    def checked_query(**kwargs):
        captured.update(kwargs)
        return original_query(**kwargs)

    monkeypatch.setattr(store.collection, "query", checked_query)

    results = store.search(
        "access policy",
        UserPrincipal(user_id="alice"),
        top_k=5,
    )

    assert len(results) == 1
    assert captured["n_results"] <= 50
    assert "$and" in captured["where"]
    assert "$or" in captured["where"]["$and"][1]


def test_pdf_page_limit_is_configurable():
    from app.core.config import Settings

    settings = Settings(
        _env_file=None,
        pdf_max_pages=10,
        pdf_max_page_chars=2000,
        pdf_max_extracted_chars=10000,
    )

    assert settings.pdf_max_pages == 10
    assert settings.pdf_max_page_chars == 2000
    assert settings.pdf_max_extracted_chars == 10000


def test_delete_document_requires_owner(store):
    store.add_chunks(
        [
            make_chunk(
                chunk_id="delete-owner-chunk",
                document_id="delete-owner-document",
                owner_id="alice",
            )
        ]
    )

    deleted = store.delete_document(
        "delete-owner-document",
        UserPrincipal(user_id="alice"),
    )

    assert deleted == 1
    assert store.count() == 0


def test_delete_document_does_not_delete_another_users_document(store):
    store.add_chunks(
        [
            make_chunk(
                chunk_id="delete-private-bob",
                document_id="bob-private-document",
                owner_id="bob",
            )
        ]
    )

    deleted = store.delete_document(
        "bob-private-document",
        UserPrincipal(user_id="alice", roles=("reader",)),
    )

    assert deleted == 0
    assert store.count() == 1


def test_delete_document_fails_closed_for_mixed_ownership(store):
    store.add_chunks(
        [
            make_chunk(
                chunk_id="mixed-alice",
                document_id="mixed-document",
                owner_id="alice",
            ),
            make_chunk(
                chunk_id="mixed-bob",
                document_id="mixed-document",
                owner_id="bob",
            ),
        ]
    )

    with pytest.raises(VectorStoreError, match="inconsistent ownership"):
        store.delete_document(
            "mixed-document",
            UserPrincipal(user_id="alice"),
        )

    assert store.count() == 2


def test_delete_document_returns_zero_when_missing(store):
    assert (
        store.delete_document(
            "missing-document",
            UserPrincipal(user_id="alice"),
        )
        == 0
    )


def test_delete_document_rejects_unauthenticated_principal(store):
    with pytest.raises(VectorStoreError, match="authenticated"):
        store.delete_document(
            "some-document",
            UserPrincipal(user_id="alice", is_authenticated=False),
        )


def test_add_chunks_rolls_back_partial_batch_failure_and_preserves_existing_data(
    tmp_path,
    monkeypatch,
):
    vector_store = ChromaVectorStore(
        embedding_provider=FakeEmbeddings(),
        settings=make_settings(tmp_path, ingestion_batch_size=1),
    )

    existing = make_chunk(
        chunk_id="pre-existing-chunk",
        document_id="pre-existing-document",
    )
    assert vector_store.add_chunks([existing]) == 1

    original_add = vector_store.collection.add
    add_calls = 0

    def partially_failing_add(**kwargs):
        nonlocal add_calls
        add_calls += 1
        original_add(**kwargs)
        if add_calls == 2:
            raise RuntimeError("simulated failure after partial persistence")

    monkeypatch.setattr(vector_store.collection, "add", partially_failing_add)

    incoming = [
        make_chunk(
            chunk_id="incoming-chunk-1",
            document_id="incoming-document",
            content="First incoming batch.",
        ),
        make_chunk(
            chunk_id="incoming-chunk-2",
            document_id="incoming-document",
            content="Second incoming batch.",
        ),
    ]

    with pytest.raises(VectorStoreError, match="Unable to persist"):
        vector_store.add_chunks(incoming)

    stored = vector_store.collection.get(include=["documents", "metadatas"])
    assert stored["ids"] == ["pre-existing-chunk"]
    assert stored["documents"] == [existing.content]
    assert stored["metadatas"][0]["document_id"] == "pre-existing-document"
    assert vector_store.count() == 1




def test_cancellation_before_first_batch_writes_nothing(store):
    cancellation_event = Event()
    cancellation_event.set()

    with pytest.raises(IngestionCancelledError):
        store.add_chunks(
            [make_chunk()],
            cancellation_event=cancellation_event,
        )

    assert store.count() == 0


def test_cancellation_after_completed_batch_rolls_back_and_preserves_existing_data(
    tmp_path,
):
    cancellation_event = Event()
    vector_store = ChromaVectorStore(
        embedding_provider=FakeEmbeddings(),
        settings=make_settings(tmp_path, ingestion_batch_size=1),
    )

    existing = make_chunk(
        chunk_id="preserved-existing-chunk",
        document_id="preserved-existing-document",
    )
    assert vector_store.add_chunks([existing]) == 1

    def incoming_chunks():
        yield make_chunk(
            chunk_id="cancel-incoming-1",
            document_id="cancel-incoming-document",
            content="First incoming batch.",
        )
        cancellation_event.set()
        yield make_chunk(
            chunk_id="cancel-incoming-2",
            document_id="cancel-incoming-document",
            content="Second incoming batch.",
        )

    with pytest.raises(IngestionCancelledError):
        vector_store.add_chunks(
            incoming_chunks(),
            cancellation_event=cancellation_event,
        )

    stored = vector_store.collection.get(
        include=["documents", "metadatas"],
    )

    assert stored["ids"] == ["preserved-existing-chunk"]
    assert stored["documents"] == [existing.content]
    assert stored["metadatas"][0]["document_id"] == (
        "preserved-existing-document"
    )
    assert vector_store.count() == 1


def test_ingestion_emits_batch_performance_metrics(store, caplog):
    chunks = [
        make_chunk(
            chunk_id=f"metrics-chunk-{index}",
            document_id="metrics-document",
            content=f"Metrics test chunk {index}.",
        )
        for index in range(3)
    ]

    with caplog.at_level(logging.INFO, logger="app.retrieval.chroma_store"):
        result = store.add_chunks(chunks)

    assert result == 3

    record = next(
        record
        for record in caplog.records
        if getattr(record, "event", None) == "chroma_ingestion_performance"
    )

    assert record.batch_count == 1
    assert record.chunks_processed == 3
    assert record.embedding_seconds >= 0
    assert record.vector_validation_seconds >= 0
    assert record.chroma_write_seconds >= 0
    assert record.existing_lookup_seconds >= 0
    assert record.total_seconds >= 0
