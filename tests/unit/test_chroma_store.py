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


def test_exact_hybrid_search_recovers_top_match_and_isolates_unauthorized(
    tmp_path,
    monkeypatch,
):
    """Collections above 50 chunks use exact authorized cosine + lexical recall."""
    import numpy as np

    dim = 8

    class KeywordVectorEmbeddings:
        def _embed(self, text):
            lower = text.casefold()
            vec = [0.0] * dim
            if "retention" in lower or "retains" in lower:
                vec[0] = 1.0
            elif "backup" in lower or "recovery" in lower:
                vec[1] = 1.0
            else:
                vec[2] = 1.0
            arr = np.asarray(vec, dtype=np.float32)
            return (arr / np.linalg.norm(arr)).tolist()

        def embed_documents(self, texts):
            return [self._embed(text) for text in texts]

        def embed_query(self, text):
            return self._embed(text)

    class RecordingReranker:
        def __init__(self):
            self.received_passages = []

        def score(self, _query, passages):
            self.received_passages = list(passages)
            return [
                5.0 if "7 years" in p else -6.0
                for p in passages
            ]

    reranker = RecordingReranker()
    vector_store = ChromaVectorStore(
        embedding_provider=KeywordVectorEmbeddings(),
        settings=make_settings(
            tmp_path,
            embedding_dimension=dim,
            relevance_threshold=0.40,
            local_reranker_score_threshold=-5.0,
        ),
        reranker=reranker,
    )

    chunks = [
        make_chunk(
            chunk_id=f"noise-{index}",
            document_id="doc-noise",
            owner_id="alice",
            content=f"Standard operational procedure boilerplate paragraph {index}.",
        )
        for index in range(60)
    ]
    chunks.append(
        make_chunk(
            chunk_id="target-retention",
            document_id="doc-policy",
            owner_id="alice",
            content="Regional archive retains completed vendor records for 7 years.",
        )
    )
    chunks.append(
        make_chunk(
            chunk_id="secret-mallory",
            document_id="doc-mallory",
            owner_id="mallory",
            roles=(),
            content="Secret retention record retains data for 7 years for Mallory only.",
        )
    )
    vector_store.add_chunks(chunks)

    # Even if ChromaDB's approximate query() would miss the target, the exact
    # authorized path must not depend on it.
    monkeypatch.setattr(
        vector_store.collection,
        "query",
        lambda **_kwargs: (_ for _ in ()).throw(
            AssertionError("collection.query should not be used for 62 chunks")
        ),
    )

    results = vector_store.search(
        "archive retention period",
        UserPrincipal(user_id="alice"),
        top_k=5,
    )

    assert len(results) == 1
    assert results[0].metadata["chunk_id"] == "target-retention"
    assert all("Mallory" not in p for p in reranker.received_passages)
    assert len(reranker.received_passages) <= 50


def test_exact_hybrid_lexical_path_recovers_rare_code_even_with_low_cosine(
    tmp_path,
):
    """Exact lexical stem matching rescues rare identifiers/acronyms for reranking."""
    dim = 4

    class FlatEmbeddings:
        def embed_documents(self, texts):
            return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

        def embed_query(self, text):
            return [0.0, 1.0, 0.0, 0.0]

    class ExactMatchReranker:
        def __init__(self):
            self.received = []

        def score(self, _query, passages):
            self.received = list(passages)
            return [6.0 if "ZX-904" in p else -8.0 for p in passages]

    reranker = ExactMatchReranker()
    vector_store = ChromaVectorStore(
        embedding_provider=FlatEmbeddings(),
        settings=make_settings(
            tmp_path,
            embedding_dimension=dim,
            relevance_threshold=0.40,
            local_reranker_score_threshold=-5.0,
        ),
        reranker=reranker,
    )

    chunks = [
        make_chunk(
            chunk_id=f"filler-{i}",
            document_id="doc-filler",
            owner_id="alice",
            content=f"General guideline section {i} covering routine procedures.",
        )
        for i in range(60)
    ]
    chunks.append(
        make_chunk(
            chunk_id="code-chunk",
            document_id="doc-codes",
            owner_id="alice",
            content="Exception code ZX-904 applies to cross-border invoice audits.",
        )
    )
    vector_store.add_chunks(chunks)

    results = vector_store.search(
        "What does exception code ZX-904 cover?",
        UserPrincipal(user_id="alice"),
        top_k=5,
    )

    assert len(results) == 1
    assert results[0].metadata["chunk_id"] == "code-chunk"


def test_exact_hybrid_rejects_boolean_and_malformed_vectors_and_handles_zero_vector(
    tmp_path,
    monkeypatch,
    caplog,
):
    """Exact hybrid rejects boolean/malformed vectors and safely handles zero vectors."""
    dim = 4

    class UnitEmbeddings:
        def embed_documents(self, texts):
            return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

        def embed_query(self, text):
            return [1.0, 0.0, 0.0, 0.0]

    vector_store = ChromaVectorStore(
        embedding_provider=UnitEmbeddings(),
        settings=make_settings(
            tmp_path,
            embedding_dimension=dim,
            relevance_threshold=0.50,
        ),
    )

    good_chunk = make_chunk(chunk_id="good-0", owner_id="alice", content="Valid passage.")
    zero_meta = dict(good_chunk.metadata, chunk_id="zero-1")
    bool_meta = dict(good_chunk.metadata, chunk_id="bool-2")
    bad_dim_meta = dict(good_chunk.metadata, chunk_id="baddim-3")
    nan_meta = dict(good_chunk.metadata, chunk_id="nan-4")
    str_meta = dict(good_chunk.metadata, chunk_id="str-5")
    nested_meta = dict(good_chunk.metadata, chunk_id="nested-6")

    # Report total > 50 to activate exact_hybrid path.
    monkeypatch.setattr(vector_store.collection, "count", lambda: 60)
    monkeypatch.setattr(
        vector_store.collection,
        "get",
        lambda **_kwargs: {
            "ids": ["good-0", "zero-1", "bool-2", "baddim-3", "nan-4", "str-5", "nested-6"],
            "documents": ["Valid passage."] * 7,
            "metadatas": [
                good_chunk.metadata,
                zero_meta,
                bool_meta,
                bad_dim_meta,
                nan_meta,
                str_meta,
                nested_meta,
            ],
            "embeddings": [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
                [True, False, True, False],
                [1.0, 0.0],
                [float("nan"), 0.0, 0.0, 0.0],
                "not-a-vector",
                [[1.0, 0.0, 0.0, 0.0]],
            ],
        },
    )

    with caplog.at_level(logging.INFO, logger="app.retrieval.chroma_store"):
        results = vector_store.search("valid passage", UserPrincipal(user_id="alice"))

    assert [item.metadata["chunk_id"] for item in results] == ["good-0"]
    assert "invalid_candidates=5" in caplog.text
    assert "authorized=2" in caplog.text
    assert "below_threshold=1" in caplog.text


def test_exact_hybrid_handles_zero_query_vector_and_empty_embeddings(
    tmp_path,
    monkeypatch,
):
    """Zero query vector and empty embeddings return [] without error."""
    dim = 4

    class ZeroQueryEmbeddings:
        def embed_documents(self, texts):
            return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

        def embed_query(self, text):
            return [0.0, 0.0, 0.0, 0.0]

    vector_store = ChromaVectorStore(
        embedding_provider=ZeroQueryEmbeddings(),
        settings=make_settings(tmp_path, embedding_dimension=dim),
    )
    chunk = make_chunk(chunk_id="c-1", owner_id="alice", content="Authorized text.")

    monkeypatch.setattr(vector_store.collection, "count", lambda: 60)
    monkeypatch.setattr(
        vector_store.collection,
        "get",
        lambda **_kwargs: {
            "ids": ["c-1"],
            "documents": ["Authorized text."],
            "metadatas": [chunk.metadata],
            "embeddings": [[1.0, 0.0, 0.0, 0.0]],
        },
    )
    assert vector_store.search("test", UserPrincipal(user_id="alice")) == []

    monkeypatch.setattr(
        vector_store.collection,
        "get",
        lambda **_kwargs: {
            "ids": [],
            "documents": [],
            "metadatas": [],
            "embeddings": [],
        },
    )
    assert vector_store.search("test", UserPrincipal(user_id="alice")) == []


def test_exact_hybrid_diagnostics_reflect_full_authorized_pool(tmp_path, caplog):
    """authorized_count and below_threshold_count reflect the full authorized pool."""
    dim = 4

    class ConstantEmbeddings:
        def embed_documents(self, texts):
            return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

        def embed_query(self, text):
            return [1.0, 0.0, 0.0, 0.0]

    class SelectiveReranker:
        def score(self, _query, passages):
            return [5.0 if "needle" in p else -6.0 for p in passages]

    vector_store = ChromaVectorStore(
        embedding_provider=ConstantEmbeddings(),
        settings=make_settings(
            tmp_path,
            embedding_dimension=dim,
            local_reranker_score_threshold=-5.0,
        ),
        reranker=SelectiveReranker(),
    )
    chunks = [
        make_chunk(
            chunk_id=f"c-{i}",
            owner_id="alice",
            content="needle passage" if i == 0 else f"filler text {i}",
        )
        for i in range(60)
    ]
    vector_store.add_chunks(chunks)

    with caplog.at_level(logging.INFO, logger="app.retrieval.chroma_store"):
        results = vector_store.search("needle", UserPrincipal(user_id="alice"), top_k=5)

    assert len(results) == 1
    assert "authorized=60" in caplog.text
    assert "below_threshold=59" in caplog.text
    assert "accepted=1" in caplog.text
    assert "mode=exact_hybrid" in caplog.text


def test_identifier_heading_anchor_and_continuation_expansion_across_chunks(tmp_path):
    """Generic compound-ID section outranks summary refs and expands consecutive list chunks."""
    dim = 4

    class FlatEmbeddings:
        def embed_documents(self, texts):
            return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

        def embed_query(self, text):
            return [1.0, 0.0, 0.0, 0.0]

    class TableBiasReranker:
        def score(self, _query, passages):
            out = []
            for p in passages:
                if "REQ-9(5)" in p:
                    out.append(-0.5)
                elif "REQ-9 ACCESS GOVERNANCE" in p:
                    out.append(-2.0)
                else:
                    out.append(-4.5)
            return out

    vector_store = ChromaVectorStore(
        embedding_provider=FlatEmbeddings(),
        settings=make_settings(
            tmp_path,
            embedding_dimension=dim,
            local_reranker_score_threshold=-5.0,
        ),
        reranker=TableBiasReranker(),
    )

    def paged_chunk(chunk_id, page, idx, content, owner="alice"):
        ch = make_chunk(chunk_id=chunk_id, document_id="doc-gov", owner_id=owner, content=content)
        ch.metadata["page_number"] = page
        ch.metadata["chunk_index"] = idx
        return ch

    chunks = [
        paged_chunk(f"noise-{i}", 10 + (i // 4), i % 4, f"Routine handbook paragraph {i}.")
        for i in range(52)
    ]
    chunks.extend([
        paged_chunk(
            "summary-table",
            99,
            0,
            "REQ-9(5) AUTOMATED REVIEW\nREQ-9(6) PRIVILEGED ACCESS\nREQ-9(7) REPORTING",
        ),
        paged_chunk(
            "req9-part1",
            12,
            0,
            "REQ-9 ACCESS GOVERNANCE\nControl:\n"
            "a. Define allowed account types;\n"
            "b. Assign owners;\n"
            "c. Enforce prerequisites;\n"
            "d. Specify:\n"
            "1. Authorized users;\n"
            "2. Role membership;",
        ),
        paged_chunk(
            "req9-part2",
            12,
            1,
            "3. Privileges for each account;\n"
            "e. Require approval;\n"
            "f. Manage lifecycle;\n"
            "g. Monitor usage;\n"
            "h. Notify owners:\n"
            "1. Unused accounts;\n"
            "2. Transfers;",
        ),
        paged_chunk(
            "req9-part3",
            12,
            2,
            "i. Authorize access:\n"
            "1. Valid authorization;\n"
            "2. Intended usage;\n"
            "j. Review compliance;\n"
            "k. Rotate shared credentials;\n"
            "l. Align with offboarding.\n"
            "Discussion: Background commentary starts here.",
        ),
        paged_chunk(
            "req9-discussion",
            12,
            3,
            "Additional background commentary that should not expand past Discussion.",
        ),
    ])
    vector_store.add_chunks(chunks)

    query = (
        "List every requirement from REQ-9 (Access Governance), including all "
        "lettered requirements and their numbered sub-requirements, in order. "
        "Do not omit any requirement."
    )
    principal = UserPrincipal(user_id="alice")
    initial = vector_store.search(query, principal, top_k=5)
    assert initial[0].metadata["chunk_id"] == "req9-part1"
    assert initial[0].score_type == "reranker_logit"
    assert initial[0].relevance_score == pytest.approx(-2.0)
    assert 0.0 <= initial[0].cosine_similarity <= 1.0

    expanded = vector_store.expand_authorized_neighbors(query, initial, principal)
    ids = [c.metadata["chunk_id"] for c in expanded]
    assert ids[:3] == ["req9-part1", "req9-part2", "req9-part3"]
    assert "req9-discussion" not in ids
    assert expanded[1].score_type == "context_continuation"
    assert expanded[1].cosine_similarity is None


def test_continuation_expansion_crosses_page_boundary_and_blocks_unauthorized(tmp_path):
    """Cross-page list continuation preserves pages and never includes unauthorized chunks."""
    dim = 4

    class FlatEmbeddings:
        def embed_documents(self, texts):
            return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

        def embed_query(self, text):
            return [1.0, 0.0, 0.0, 0.0]

    vector_store = ChromaVectorStore(
        embedding_provider=FlatEmbeddings(),
        settings=make_settings(tmp_path, embedding_dimension=dim, relevance_threshold=0.50),
    )

    def mk(cid, page, idx, content, owner="alice"):
        ch = make_chunk(
            chunk_id=cid,
            document_id="doc-mp",
            owner_id=owner,
            roles=(),
            content=content,
        )
        ch.metadata["page_number"] = page
        ch.metadata["chunk_index"] = idx
        return ch

    p1 = mk("p1-c0", 1, 0, "SOP-4 DEPLOYMENT STEPS\na. Build artifact;\nb. Run tests;")
    p2 = mk("p2-c0", 2, 0, "c. Stage release;\nd. Verify health checks.")
    p2_secret = mk("p2-c1", 2, 1, "e. Secret restricted step for Bob only.", owner="bob")
    vector_store.add_chunks([p1, p2, p2_secret])

    alice = UserPrincipal(user_id="alice")
    anchor_results = vector_store.search("List all steps from SOP-4", alice, top_k=2)
    anchor = next(c for c in anchor_results if c.metadata["chunk_id"] == "p1-c0")
    assert anchor.score_type == "cosine"
    assert anchor.cosine_similarity == pytest.approx(anchor.relevance_score)

    expanded = vector_store.expand_authorized_neighbors(
        "List all steps from SOP-4 in order.",
        [anchor],
        alice,
    )
    assert [c.metadata["chunk_id"] for c in expanded] == ["p1-c0", "p2-c0"]
    assert [c.metadata["page_number"] for c in expanded] == [1, 2]
    assert all("Secret restricted" not in c.content for c in expanded)


def test_ordinary_short_question_is_not_flagged_exhaustive():
    from app.core.text_normalization import is_exhaustive_query

    assert is_exhaustive_query("What is the retention period?") is False
    assert is_exhaustive_query("Where is the recovery region?") is False
    assert is_exhaustive_query("What is the Wi-Fi password?") is False
    assert is_exhaustive_query(
        "List every requirement from REQ-9, including numbered sub-requirements, in order."
    ) is True


def test_filename_matching_improves_hybrid_selection_and_prefixes_reranker(tmp_path):
    """Filename tokens rescue matching docs into the pool and prefix reranker input only."""
    dim = 4

    class FlatEmbeddings:
        def embed_documents(self, texts):
            return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

        def embed_query(self, text):
            return [0.0, 1.0, 0.0, 0.0]

    class PrefixAwareReranker:
        def __init__(self):
            self.received = []

        def score(self, _query, passages):
            self.received = list(passages)
            return [
                4.5 if ("Document: Alex Rivera ML Engineer Resume" in p and "Python" in p) else -8.0
                for p in passages
            ]

    reranker = PrefixAwareReranker()
    vector_store = ChromaVectorStore(
        embedding_provider=FlatEmbeddings(),
        settings=make_settings(
            tmp_path,
            embedding_dimension=dim,
            local_reranker_score_threshold=-5.0,
        ),
        reranker=reranker,
    )

    filler = []
    for i in range(60):
        ch = make_chunk(
            chunk_id=f"filler-{i}",
            document_id="doc-filler",
            owner_id="alice",
            content=f"General policy paragraph {i}.",
        )
        ch.metadata["source"] = "general_policy_manual.pdf"
        filler.append(ch)

    resume_chunk = make_chunk(
        chunk_id="resume-skills",
        document_id="doc-resume",
        owner_id="alice",
        content="Technical skills: Python, PyTorch, FastAPI, Docker.",
    )
    resume_chunk.metadata["source"] = "Alex_Rivera-ML_Engineer_Resume.pdf"

    vector_store.add_chunks([*filler, resume_chunk])
    results = vector_store.search(
        "What technical skills are listed in my resume?",
        UserPrincipal(user_id="alice"),
        top_k=5,
    )

    assert len(results) == 1
    assert results[0].metadata["chunk_id"] == "resume-skills"
    # Stored content must remain unmodified (no "Document:" prefix leaked).
    assert results[0].content == "Technical skills: Python, PyTorch, FastAPI, Docker."
    assert any(
        p.startswith("Document: Alex Rivera ML Engineer Resume\n")
        for p in reranker.received
    )


def test_generic_filename_words_and_runbook_handbook_behave_generically(tmp_path):
    """Distinctive terms (handbook, runbook) help; generic words (final, pdf) do not."""
    from app.retrieval.chroma_store import _normalize_source_filename, _select_hybrid_indices

    assert _normalize_source_filename("ops-incident_runbook.v2.md") == "ops incident runbook v2"
    assert _normalize_source_filename("C:\\Users\\demo\\team_handbook.pdf") == "team handbook"

    docs = [
        "Quarterly update notes.",
        "Restart gateway service on timeout.",
        "Escalation hours are Monday to Friday.",
    ]
    sources = [
        "final_document.pdf",
        "incident_runbook.md",
        "operations_handbook.pdf",
    ]
    sims = __import__("numpy").asarray([0.1, 0.1, 0.1], dtype=__import__("numpy").float32)

    rb = _select_hybrid_indices(
        "What is in the runbook?", docs, sims, dense_limit=0, lexical_limit=1, sources=sources
    )
    hb = _select_hybrid_indices(
        "Check the handbook", docs, sims, dense_limit=0, lexical_limit=1, sources=sources
    )
    generic = _select_hybrid_indices(
        "What is in the final document pdf?",
        docs,
        sims,
        dense_limit=0,
        lexical_limit=3,
        sources=sources,
    )
    assert rb == [1]
    assert hb == [2]
    assert generic == []


def test_unauthorized_filename_match_never_leaks_or_bypasses_threshold(tmp_path):
    """Unauthorized matching filenames never enter reranking; low-score matches still abstain."""
    dim = 4

    class FlatEmbeddings:
        def embed_documents(self, texts):
            return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

        def embed_query(self, text):
            return [1.0, 0.0, 0.0, 0.0]

    class RejectingReranker:
        def __init__(self):
            self.received = []

        def score(self, _query, passages):
            self.received = list(passages)
            return [-9.5 for _ in passages]

    reranker = RejectingReranker()
    vector_store = ChromaVectorStore(
        embedding_provider=FlatEmbeddings(),
        settings=make_settings(
            tmp_path,
            embedding_dimension=dim,
            local_reranker_score_threshold=-5.0,
        ),
        reranker=reranker,
    )

    chunks = []
    for i in range(55):
        ch = make_chunk(
            chunk_id=f"a-{i}",
            document_id="doc-a",
            owner_id="alice",
            roles=(),
            content=f"Standard procedure text {i}.",
        )
        ch.metadata["source"] = "team_handbook.pdf"
        chunks.append(ch)

    secret = make_chunk(
        chunk_id="bob-resume",
        document_id="doc-bob",
        owner_id="bob",
        roles=(),
        content="Bob confidential resume content.",
    )
    secret.metadata["source"] = "Bob_Resume.pdf"

    alice_resume = make_chunk(
        chunk_id="alice-resume",
        document_id="doc-alice-resume",
        owner_id="alice",
        roles=(),
        content="Alice profile details.",
    )
    alice_resume.metadata["source"] = "Alice_Resume.pdf"

    vector_store.add_chunks([*chunks, secret, alice_resume])
    results = vector_store.search(
        "What is the cafeteria menu in the resume?",
        UserPrincipal(user_id="alice"),
        top_k=5,
    )

    # Below threshold must still abstain even though Alice's filename matched "resume".
    assert results == []
    # Bob's private resume must never reach the reranker.
    assert all("Bob Resume" not in p and "Bob confidential" not in p for p in reranker.received)


def test_document_id_filter_scopes_search_and_blocks_unauthorized_access(tmp_path):
    """Explicit document_id restricts candidates, preserves global mode, and enforces auth."""
    from app.retrieval.chroma_store import (
        DocumentAccessDeniedError,
        DocumentNotFoundError,
    )

    dim = 4

    class UnitEmbeddings:
        def embed_documents(self, texts):
            return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

        def embed_query(self, text):
            return [1.0, 0.0, 0.0, 0.0]

    vector_store = ChromaVectorStore(
        embedding_provider=UnitEmbeddings(),
        settings=make_settings(tmp_path, embedding_dimension=dim, relevance_threshold=0.50),
    )

    doc_a = make_chunk(
        chunk_id="a-1",
        document_id="doc-alice-1",
        owner_id="alice",
        roles=(),
        content="Alice document one content.",
    )
    doc_a2 = make_chunk(
        chunk_id="a-2",
        document_id="doc-alice-2",
        owner_id="alice",
        roles=(),
        content="Alice document two content.",
    )
    doc_b = make_chunk(
        chunk_id="b-1",
        document_id="doc-bob-secret",
        owner_id="bob",
        roles=(),
        content="Bob confidential content.",
    )
    vector_store.add_chunks([doc_a, doc_a2, doc_b])

    alice = UserPrincipal(user_id="alice")
    # Global retrieval returns both Alice documents, never Bob's.
    global_hits = vector_store.search("content", alice, top_k=5)
    assert {c.metadata["document_id"] for c in global_hits} == {"doc-alice-1", "doc-alice-2"}

    # Scoped retrieval returns ONLY doc-alice-1.
    scoped_hits = vector_store.search("content", alice, top_k=5, document_id="doc-alice-1")
    assert [c.metadata["document_id"] for c in scoped_hits] == ["doc-alice-1"]

    # Unauthorized document selection fails closed with DocumentAccessDeniedError.
    with pytest.raises(DocumentAccessDeniedError):
        vector_store.search("content", alice, top_k=5, document_id="doc-bob-secret")

    # Non-existent document selection raises DocumentNotFoundError.
    with pytest.raises(DocumentNotFoundError):
        vector_store.search("content", alice, top_k=5, document_id="does-not-exist")


def test_get_authorized_document_chunks_orders_compact_doc_and_enforces_limit(tmp_path):
    from app.retrieval.chroma_store import DocumentAccessDeniedError

    dim = 4

    class UnitEmbeddings:
        def embed_documents(self, texts):
            return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

        def embed_query(self, text):
            return [1.0, 0.0, 0.0, 0.0]

    vector_store = ChromaVectorStore(
        embedding_provider=UnitEmbeddings(),
        settings=make_settings(tmp_path, embedding_dimension=dim),
    )

    chunks = []
    for idx in (2, 0, 1):
        ch = make_chunk(
            chunk_id=f"r-{idx}",
            document_id="doc-resume",
            owner_id="alice",
            roles=(),
            content=f"Resume part {idx}.",
        )
        ch.metadata["page_number"] = 1
        ch.metadata["chunk_index"] = idx
        chunks.append(ch)
    vector_store.add_chunks(chunks)

    alice = UserPrincipal(user_id="alice")
    bob = UserPrincipal(user_id="bob")

    ordered = vector_store.get_authorized_document_chunks("doc-resume", alice, max_chunks=10)
    assert [c.metadata["chunk_index"] for c in ordered] == [0, 1, 2]
    assert all(c.score_type == "document_scope" for c in ordered)

    # Exceeding max_chunks returns [] (does not dump large docs).
    assert vector_store.get_authorized_document_chunks("doc-resume", alice, max_chunks=2) == []

    # Unauthorized caller is rejected.
    with pytest.raises(DocumentAccessDeniedError):
        vector_store.get_authorized_document_chunks("doc-resume", bob)


def test_extract_identifiers_recognizes_parenthesized_and_existing_forms():
    from app.core.text_normalization import extract_identifiers

    assert extract_identifiers("Compare AC-2(3) and AC-2(12) controls.") == {
        "ac-2(3)",
        "ac-2(12)",
    }
    assert extract_identifiers("See SEC-4(a) and ISO-27001(A.5) for details.") == {
        "sec-4(a)",
        "iso-27001(a.5)",
    }
    # Existing forms remain unchanged; space before '(' keeps base identifier.
    assert extract_identifiers(
        "Review AC-2 (Account Management), REQ-14, SEC-4.1, and v2.1."
    ) == {"ac-2", "req-14", "sec-4.1", "v2.1"}
    # Trailing alphanumeric or prose-only words with parens do not match.
    assert extract_identifiers("Ignore foo(1) and AC-2(3)extra.") == set()


def test_contains_standalone_identifier_handles_parenthesized_sub_ids():
    from app.retrieval.chroma_store import _contains_standalone_identifier

    assert _contains_standalone_identifier("See AC-2(3) Disable Accounts.", "ac-2(3)") is True
    assert _contains_standalone_identifier("See AC-2(30) instead.", "ac-2(3)") is False
    assert _contains_standalone_identifier("See AC-2 base control.", "ac-2(3)") is False
    assert _contains_standalone_identifier("See AC-2(3) enhancement.", "ac-2") is False


def test_continuation_crosses_pdf_running_header_and_incomplete_ending():
    from app.retrieval.chroma_store import (
        _detect_repeated_edge_lines,
        _looks_like_continuation,
    )

    page_1 = (
        "ACME STANDARD, REV. 2   SECURITY CONTROLS\n"
        "_________________________________________\n"
        "CHAPTER THREE   PAGE 12\n"
        "This publication is available free from https://example.org/doc\n\n"
        "SC-7 BOUNDARY PROTECTION\n"
        "Managed interfaces include gateways, routers, or encrypted tunnels implemented within a"
    )
    page_2_cont = (
        "ACME STANDARD, REV. 2   SECURITY CONTROLS\n"
        "_________________________________________\n"
        "CHAPTER THREE   PAGE 13\n"
        "This publication is available free from https://example.org/doc\n\n"
        "system to control communications at key boundaries."
    )
    page_2_new_section = (
        "ACME STANDARD, REV. 2   SECURITY CONTROLS\n"
        "_________________________________________\n"
        "CHAPTER THREE   PAGE 13\n\n"
        "SC-8 TRANSMISSION CONFIDENTIALITY\n"
        "Protect transmitted information."
    )
    repeated = _detect_repeated_edge_lines([(12, page_1), (13, page_2_cont)])

    assert _looks_like_continuation(page_1, page_2_cont, {"sc-7"}, repeated_lines=repeated) is True
    assert (
        _looks_like_continuation(
            "Complete policy sentence ends properly.",
            page_2_new_section,
            {"sc-7"},
            repeated_lines=repeated,
        )
        is False
    )
    assert (
        _looks_like_continuation(
            "Complete policy sentence ends properly.",
            "An unrelated paragraph begins here.",
            {"sc-7"},
        )
        is False
    )


def test_expand_authorized_neighbors_respects_max_expansion_and_auth(tmp_path):
    dim = 4

    class UnitEmbeddings:
        def embed_documents(self, texts):
            return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

        def embed_query(self, text):
            return [1.0, 0.0, 0.0, 0.0]

    store = ChromaVectorStore(
        embedding_provider=UnitEmbeddings(),
        settings=make_settings(tmp_path, embedding_dimension=dim),
    )
    alice = UserPrincipal(user_id="alice")
    chunks = []
    specs = [
        (0, "alice", "AC-2 ACCOUNT MANAGEMENT\na. Define accounts;\nb. Assign managers;"),
        (1, "alice", "f. Create, enable, modify, disable, and remove accounts;"),
        (2, "alice", "j. Review accounts for compliance;"),
        (3, "alice", "k. Change shared authenticators;"),
        (4, "bob", "l. Secret unauthorized continuation."),
    ]
    for idx, owner_id, text in specs:
        ch = make_chunk(
            chunk_id=f"c-{idx}",
            document_id="doc-ctrl",
            owner_id=owner_id,
            roles=(),
            content=text,
        )
        ch.metadata["page_number"] = 46
        ch.metadata["chunk_index"] = idx
        chunks.append(ch)
    store.add_chunks(chunks)

    from app.retrieval.chroma_store import RetrievedChunk

    anchor = RetrievedChunk(
        content=specs[0][2],
        metadata=chunks[0].metadata,
        distance=0.1,
        relevance_score=0.9,
        cosine_similarity=0.9,
        score_type="cosine",
    )
    expanded = store.expand_authorized_neighbors(
        "How does AC-2 handle accounts?",
        [anchor],
        alice,
        max_expansion=2,
        max_total=5,
    )
    assert [c.metadata["chunk_id"] for c in expanded] == ["c-0", "c-1", "c-2"]
    assert all("unauthorized" not in c.content for c in expanded)


def test_extract_orphaned_trailing_heading_general_enterprise_patterns():
    from app.core.text_normalization import (
        extract_orphaned_trailing_heading,
        heading_matches_query,
    )

    h1 = extract_orphaned_trailing_heading(
        "Related Controls: None.\n(3) ACCOUNT MANAGEMENT | DISABLE ACCOUNTS"
    )
    assert h1 == "(3) ACCOUNT MANAGEMENT | DISABLE ACCOUNTS"
    assert heading_matches_query(h1, "What does AC-2(3) Disable Accounts require?") is True
    assert heading_matches_query(h1, "What is the travel reimbursement policy?") is False

    h2 = extract_orphaned_trailing_heading("Overview text.\n4.2 Data Retention Policy")
    assert h2 == "4.2 Data Retention Policy"
    assert heading_matches_query(h2, "Explain the data retention requirements.") is True

    h3 = extract_orphaned_trailing_heading("Section 7.1 Incident Escalation")
    assert h3 == "Section 7.1 Incident Escalation"

    # Rejects prose, lowercase list items, and terminators.
    assert extract_orphaned_trailing_heading("The policy requires annual review.") is None
    assert extract_orphaned_trailing_heading("(a) the user must re-authenticate") is None
    assert extract_orphaned_trailing_heading("Related Controls: None.") is None
    assert extract_orphaned_trailing_heading("Discussion: Additional context") is None


def test_expand_orphaned_heading_retrieves_enhancement_body_and_respects_auth(tmp_path):
    dim = 4

    class UnitEmbeddings:
        def embed_documents(self, texts):
            return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

        def embed_query(self, text):
            return [1.0, 0.0, 0.0, 0.0]

    store = ChromaVectorStore(
        embedding_provider=UnitEmbeddings(),
        settings=make_settings(tmp_path, embedding_dimension=dim),
    )
    alice = UserPrincipal(user_id="alice")
    specs = [
        (
            "p456-1",
            456,
            1,
            "alice",
            "TABLE C-1: AC-2(3) DISABLE ACCOUNTS S",
        ),
        (
            "p47-4",
            47,
            4,
            "alice",
            "Related Controls: None.\n(3) ACCOUNT MANAGEMENT | DISABLE ACCOUNTS",
        ),
        (
            "p48-0",
            48,
            0,
            "alice",
            "ACME STANDARD, REV. 5   CONTROLS\n"
            "_________________________________\n"
            "CHAPTER THREE   PAGE 21\n"
            "(a) Have expired;\n"
            "(b) Are no longer associated with a user;\n"
            "(c) Are in violation of organizational policy; or\n"
            "(d) Have",
        ),
        (
            "p48-1",
            48,
            1,
            "alice",
            "been inactive for a defined period.",
        ),
        (
            "p48-2",
            48,
            2,
            "bob",
            "Secret unauthorized continuation.",
        ),
    ]
    chunks = []
    for cid, page, idx, owner_id, text in specs:
        ch = make_chunk(
            chunk_id=cid,
            document_id="doc-std",
            owner_id=owner_id,
            roles=(),
            content=text,
        )
        ch.metadata["page_number"] = page
        ch.metadata["chunk_index"] = idx
        chunks.append(ch)
    store.add_chunks(chunks)

    from app.retrieval.chroma_store import RetrievedChunk

    retrieved = [
        RetrievedChunk(
            content=specs[0][4],
            metadata=chunks[0].metadata,
            distance=0.2,
            relevance_score=6.7,
            score_type="reranker_logit",
        ),
        RetrievedChunk(
            content=specs[1][4],
            metadata=chunks[1].metadata,
            distance=0.3,
            relevance_score=2.0,
            score_type="reranker_logit",
        ),
    ]
    expanded = store.expand_orphaned_heading_neighbors(
        "What are the requirements of AC-2(3) Disable Accounts?",
        retrieved,
        alice,
        max_per_anchor=2,
        max_total=10,
    )
    assert [c.metadata["chunk_id"] for c in expanded] == ["p456-1", "p47-4", "p48-0", "p48-1"]
    assert expanded[2].score_type == "context_continuation"
    assert all("unauthorized" not in c.content for c in expanded)

    # Unrelated query does not expand orphaned heading.
    unchanged = store.expand_orphaned_heading_neighbors(
        "What is the cafeteria allowance?",
        retrieved,
        alice,
        max_per_anchor=2,
        max_total=10,
    )
    assert [c.metadata["chunk_id"] for c in unchanged] == ["p456-1", "p47-4"]


def test_summary_table_chunks_are_not_promoted_over_normative_enhancements(tmp_path):
    dim = 4

    class FlatEmbeddings:
        def embed_documents(self, texts):
            return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

        def embed_query(self, text):
            return [1.0, 0.0, 0.0, 0.0]

    class TableFavoringReranker:
        def score(self, _query, passages):
            out = []
            for p in passages:
                if "TABLE C-1" in p:
                    out.append(5.2)
                elif "AC-2(12) ACCOUNT MONITORING" in p:
                    out.append(1.2)
                elif "DISABLE ACCOUNTS" in p:
                    out.append(1.6)
                else:
                    out.append(1.8)
            return out

    store = ChromaVectorStore(
        embedding_provider=FlatEmbeddings(),
        settings=make_settings(
            tmp_path,
            embedding_dimension=dim,
            local_reranker_score_threshold=-5.0,
        ),
        reranker=TableFavoringReranker(),
    )
    alice = UserPrincipal(user_id="alice")
    docs = [
        (
            "table-c1",
            456,
            0,
            "TABLE C-1: ACCESS CONTROL FAMILY\n"
            "AC-2(1) AUTOMATED ACCOUNT MANAGEMENT S\n"
            "AC-2(2) TEMPORARY ACCOUNTS S\n"
            "AC-2(3) DISABLE ACCOUNTS S\n"
            "AC-2(12) ACCOUNT MONITORING FOR ATYPICAL USAGE O/S",
        ),
        (
            "norm-ac2-3",
            47,
            4,
            "Related Controls: None.\n(3) ACCOUNT MANAGEMENT | DISABLE ACCOUNTS",
        ),
        (
            "norm-ac2-12",
            49,
            3,
            "(12) ACCOUNT MANAGEMENT | ACCOUNT MONITORING FOR ATYPICAL USAGE\n"
            "(a) Monitor system accounts for atypical usage;",
        ),
        (
            "generic-prose",
            160,
            2,
            "Additional account security measures are applied where needed.",
        ),
    ]
    chunks = []
    for cid, page, idx, text in docs:
        ch = make_chunk(
            chunk_id=cid,
            document_id="doc-std",
            owner_id="alice",
            roles=(),
            content=text,
        )
        ch.metadata["page_number"] = page
        ch.metadata["chunk_index"] = idx
        chunks.append(ch)
    store.add_chunks(chunks)

    # Standalone AC-2(3) prefers normative heading over higher-scored table & prose.
    ac2_3_hits = store.search("What does AC-2(3) Disable Accounts require?", alice, top_k=4)
    assert ac2_3_hits[0].metadata["chunk_id"] == "norm-ac2-3"
    assert ac2_3_hits[-1].metadata["chunk_id"] == "table-c1"

    # Standalone AC-2(12) prefers normative heading over higher-scored table & prose.
    ac2_12_hits = store.search(
        "What does AC-2(12) Account Monitoring for Atypical Usage require?",
        alice,
        top_k=4,
    )
    assert ac2_12_hits[0].metadata["chunk_id"] == "norm-ac2-12"
    assert ac2_12_hits[-1].metadata["chunk_id"] == "table-c1"

    # Ordinary non-identifier query preserves raw reranker ordering untouched.
    ordinary_hits = store.search("What additional security measures apply?", alice, top_k=4)
    assert ordinary_hits[0].metadata["chunk_id"] == "table-c1"


def test_orphaned_heading_expansion_advances_past_already_retrieved_body(tmp_path):
    dim = 4

    class UnitEmbeddings:
        def embed_documents(self, texts):
            return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

        def embed_query(self, text):
            return [1.0, 0.0, 0.0, 0.0]

    store = ChromaVectorStore(
        embedding_provider=UnitEmbeddings(),
        settings=make_settings(tmp_path, embedding_dimension=dim),
    )
    alice = UserPrincipal(user_id="alice")
    specs = [
        ("p47-4", 47, 4, "Related Controls: None.\n(3) ACCOUNT MANAGEMENT | DISABLE ACCOUNTS"),
        ("p47-5", 47, 5, "Disable accounts within a defined period when the accounts:"),
        (
            "p48-0",
            48,
            0,
            "ACME STANDARD, REV. 5   CONTROLS\n"
            "_________________________________\n"
            "CHAPTER THREE   PAGE 21\n"
            "(a) Have expired;\n"
            "(b) Are no longer associated with a user;",
        ),
    ]
    chunks = []
    for cid, page, idx, text in specs:
        ch = make_chunk(
            chunk_id=cid,
            document_id="doc-std",
            owner_id="alice",
            roles=(),
            content=text,
        )
        ch.metadata["page_number"] = page
        ch.metadata["chunk_index"] = idx
        chunks.append(ch)
    store.add_chunks(chunks)

    from app.retrieval.chroma_store import RetrievedChunk

    # Both heading (p47-4) and first body fragment (p47-5) are already in top_k.
    initial = [
        RetrievedChunk(
            content=specs[0][3],
            metadata=chunks[0].metadata,
            distance=0.2,
            relevance_score=1.7,
            score_type="reranker_logit",
        ),
        RetrievedChunk(
            content=specs[1][3],
            metadata=chunks[1].metadata,
            distance=0.2,
            relevance_score=1.5,
            score_type="reranker_logit",
        ),
    ]
    expanded = store.expand_orphaned_heading_neighbors(
        "What does AC-2(3) Disable Accounts require?",
        initial,
        alice,
        max_per_anchor=2,
        max_total=10,
    )
    assert [c.metadata["chunk_id"] for c in expanded] == ["p47-4", "p48-0", "p47-5"]


def test_cross_family_parenthesized_identifiers_are_isolated():
    from app.core.text_normalization import heading_matches_query

    ac2_3_bare = "(3) ACCOUNT MANAGEMENT | DISABLE ACCOUNTS"
    au2_3_bare = "(3) EVENT LOGGING | CONTENT OF AUDIT RECORDS"
    ac2_3_explicit = "AC-2(3) DISABLE ACCOUNTS"
    au2_3_explicit = "AU-2(3) CONTENT OF AUDIT RECORDS"

    # Bare subsection headings require matching sub-token AND title overlap.
    assert heading_matches_query(ac2_3_bare, "What does AC-2(3) Disable Accounts require?") is True
    assert heading_matches_query(ac2_3_bare, "What does AU-2(3) require?") is False
    assert (
        heading_matches_query(ac2_3_bare, "What does AU-2(3) Content of Audit Records require?")
        is False
    )
    assert (
        heading_matches_query(au2_3_bare, "What does AU-2(3) Content of Audit Records require?")
        is True
    )
    assert heading_matches_query(au2_3_bare, "What does AC-2(3) Disable Accounts require?") is False

    # Explicit compound-ID headings reject conflicting parent families in both directions.
    assert (
        heading_matches_query(ac2_3_explicit, "What does AU-2(3) Disable Accounts require?")
        is False
    )
    assert (
        heading_matches_query(
            au2_3_explicit,
            "What does AC-2(3) Content of Audit Records require?",
        )
        is False
    )
    assert (
        heading_matches_query(ac2_3_explicit, "What does AC-2(3) Disable Accounts require?")
        is True
    )


def test_expand_orphaned_heading_preserves_all_original_candidates(tmp_path):
    dim = 4

    class UnitEmbeddings:
        def embed_documents(self, texts):
            return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

        def embed_query(self, text):
            return [1.0, 0.0, 0.0, 0.0]

    store = ChromaVectorStore(
        embedding_provider=UnitEmbeddings(),
        settings=make_settings(tmp_path, embedding_dimension=dim),
    )
    alice = UserPrincipal(user_id="alice")
    stored_specs = [
        ("orig-0", 1, 0, "Section 1.1 Access Policy\n(3) ACCOUNT MANAGEMENT | DISABLE ACCOUNTS"),
        ("n-0a", 2, 0, "(a) Have expired;"),
        ("n-0b", 2, 1, "(b) Are inactive;"),
        ("orig-1", 10, 0, "Policy Overview\n(3) ACCOUNT MANAGEMENT | DISABLE ACCOUNTS"),
        ("n-1a", 11, 0, "(a) Review disabled accounts;"),
        ("orig-2", 20, 0, "Original hit 2."),
        ("orig-3", 30, 0, "Original hit 3."),
        ("orig-4", 40, 0, "Original hit 4."),
    ]
    chunks = []
    for cid, page, idx, text in stored_specs:
        ch = make_chunk(
            chunk_id=cid,
            document_id="doc-std",
            owner_id="alice",
            roles=(),
            content=text,
        )
        ch.metadata["page_number"] = page
        ch.metadata["chunk_index"] = idx
        chunks.append(ch)
    store.add_chunks(chunks)

    from app.retrieval.chroma_store import RetrievedChunk

    original_ids = {"orig-0", "orig-1", "orig-2", "orig-3", "orig-4"}
    initial = [
        RetrievedChunk(
            content=text,
            metadata=ch.metadata,
            distance=0.2,
            relevance_score=1.5,
            score_type="reranker_logit",
        )
        for (cid, _p, _i, text), ch in zip(stored_specs, chunks, strict=True)
        if cid in original_ids
    ]
    # max_total=7 allows only 2 additional neighbors across the 5 original hits.
    expanded = store.expand_orphaned_heading_neighbors(
        "What does AC-2(3) Disable Accounts require?",
        initial,
        alice,
        max_per_anchor=2,
        max_total=7,
    )
    expanded_ids = [c.metadata["chunk_id"] for c in expanded]
    assert len(expanded_ids) == 7
    assert len(expanded_ids) == len(set(expanded_ids))
    # Every original candidate MUST still be present in order.
    assert [cid for cid in expanded_ids if cid in original_ids] == [
        "orig-0",
        "orig-1",
        "orig-2",
        "orig-3",
        "orig-4",
    ]
    assert "n-0a" in expanded_ids and "n-0b" in expanded_ids
    assert "n-1a" not in expanded_ids


def test_summary_table_heuristic_distinguishes_inline_references_from_catalog():
    from app.retrieval.chroma_store import _is_summary_table_chunk

    prose_with_refs = (
        "Organizations coordinate access reviews with related policy controls. "
        "See POL-1 for governance, POL-2 for ownership, POL-3 for onboarding, "
        "and POL-4 for annual review schedules."
    )
    catalog_table = (
        "TABLE C-1: POLICY INDEX\n"
        "POL-1 GOVERNANCE FRAMEWORK\n"
        "POL-2 OWNERSHIP MATRIX\n"
        "POL-3 ONBOARDING RULES\n"
        "POL-4 ANNUAL REVIEW SCHEDULE"
    )
    assert _is_summary_table_chunk(prose_with_refs) is False
    assert _is_summary_table_chunk(catalog_table) is True


def test_select_hybrid_indices_preserves_normative_heading_per_identifier():
    import numpy as np

    from app.retrieval.chroma_store import _select_hybrid_indices

    # Simulate 30 cross-references to SEC-1 and SEC-2 that would crowd out
    # SEC-3's low-cosine normative heading under a global lexical_limit=5.
    docs = [f"Related Controls: SEC-1, SEC-2 reference item {i}." for i in range(12)]
    idx_sec1 = len(docs)
    docs.append("SEC-1 ACCOUNT GOVERNANCE\na. Define accounts;")
    idx_sec2 = len(docs)
    docs.append("SEC-2 AUDIT LOGGING\na. Log security events;")
    idx_sec3 = len(docs)
    docs.append("SEC-3 SYSTEM MONITORING\na. Monitor runtime alerts;")

    similarities = np.array([0.80 - 0.01 * i for i in range(12)] + [0.40, 0.35, 0.15])
    selected = _select_hybrid_indices(
        "Explain SEC-1 account governance, SEC-2 audit logging, and SEC-3 system monitoring.",
        docs,
        similarities,
        dense_limit=3,
        lexical_limit=3,
    )

    assert idx_sec1 in selected
    assert idx_sec2 in selected
    assert idx_sec3 in selected


def test_expand_authorized_neighbors_multi_identifier_round_robin_and_auth(tmp_path):
    dim = 4

    class UnitEmbeddings:
        def embed_documents(self, texts):
            return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

        def embed_query(self, text):
            return [1.0, 0.0, 0.0, 0.0]

    store = ChromaVectorStore(
        embedding_provider=UnitEmbeddings(),
        settings=make_settings(tmp_path, embedding_dimension=dim),
    )
    alice = UserPrincipal(user_id="alice")
    specs = [
        ("pol1-0", 10, 0, "alice", "POL-1 ACCOUNT GOVERNANCE\na. Assign managers;"),
        ("pol1-1", 10, 1, "alice", "b. Review accounts quarterly;"),
        ("pol1-2", 10, 2, "alice", "c. Remove inactive accounts;"),
        ("pol2-0", 20, 0, "alice", "POL-2 EVENT LOGGING\na. Identify events;"),
        ("pol2-1", 20, 1, "alice", "b. Coordinate logging function;"),
        ("pol2-2", 20, 2, "bob", "c. Unauthorized private continuation;"),
        ("pol3-0", 30, 0, "alice", "POL-3 SYSTEM MONITORING\na. Detect attacks;"),
        ("pol3-1", 30, 1, "alice", "b. Identify unauthorized use;"),
    ]
    chunks = []
    for cid, page, idx, owner_id, text in specs:
        ch = make_chunk(
            chunk_id=cid,
            document_id="doc-policy",
            owner_id=owner_id,
            roles=(),
            content=text,
        )
        ch.metadata["page_number"] = page
        ch.metadata["chunk_index"] = idx
        chunks.append(ch)
    store.add_chunks(chunks)

    from app.retrieval.chroma_store import RetrievedChunk

    by_id = {c.metadata["chunk_id"]: c for c in chunks}
    initial = [
        RetrievedChunk(
            content=specs[0][4],
            metadata=by_id["pol1-0"].metadata,
            distance=0.1,
            relevance_score=1.0,
            score_type="reranker_logit",
        ),
        RetrievedChunk(
            content=specs[3][4],
            metadata=by_id["pol2-0"].metadata,
            distance=0.1,
            relevance_score=0.9,
            score_type="reranker_logit",
        ),
        RetrievedChunk(
            content=specs[6][4],
            metadata=by_id["pol3-0"].metadata,
            distance=0.1,
            relevance_score=0.8,
            score_type="reranker_logit",
        ),
    ]

    # Budget allows 3 extra chunks (max_total=6 - 3 initial = 3):
    # round-robin MUST give 1 continuation to EACH of POL-1, POL-2, and POL-3.
    expanded = store.expand_authorized_neighbors(
        "Cover POL-1 account governance, POL-2 event logging, and POL-3 system monitoring.",
        initial,
        alice,
        max_expansion=2,
        max_total=6,
    )
    expanded_ids = [c.metadata["chunk_id"] for c in expanded]
    assert expanded_ids == ["pol1-0", "pol1-1", "pol2-0", "pol2-1", "pol3-0", "pol3-1"]
    assert all("Unauthorized" not in c.content for c in expanded)

    # With larger budget, unauthorized pol2-2 is still excluded.
    expanded_full = store.expand_authorized_neighbors(
        "Cover POL-1 account governance, POL-2 event logging, and POL-3 system monitoring.",
        initial,
        alice,
        max_expansion=2,
        max_total=10,
    )
    full_ids = [c.metadata["chunk_id"] for c in expanded_full]
    assert "pol1-2" in full_ids
    assert "pol2-2" not in full_ids
    assert all("Unauthorized" not in c.content for c in expanded_full)
