"""Isolated security and integration tests for ChromaDB reranking."""

import importlib
import json
import sys
import types
from unittest.mock import MagicMock

import pytest


class FakeEmbeddings:
    def embed_query(self, text):
        return [1.0, 0.0, 0.0]

    def embed_documents(self, texts):
        return [[1.0, 0.0, 0.0] for _ in texts]


class FakeCollection:
    def __init__(self, documents):
        self.documents = documents

    def count(self):
        return len(self.documents)

    def query(self, **kwargs):
        return {
            "ids": [[item["metadata"]["chunk_id"] for item in self.documents]],
            "documents": [[item["content"] for item in self.documents]],
            "metadatas": [[item["metadata"] for item in self.documents]],
            "distances": [[item["distance"] for item in self.documents]],
        }


class FakeClient:
    def __init__(self, collection):
        self.collection = collection

    def get_or_create_collection(self, **kwargs):
        return self.collection


class FakeReranker:
    def __init__(self, scores=None, error=None):
        self.scores = scores or []
        self.error = error
        self.received_query = None
        self.received_passages = None

    def score(self, query, passages):
        self.received_query = query
        self.received_passages = passages

        if self.error:
            raise self.error

        return self.scores


def make_metadata(owner_id="alice", roles=()):
    return {
        "chunk_id": f"chunk-{owner_id}",
        "document_id": f"document-{owner_id}",
        "classification": "internal",
        "owner_id": owner_id,
        "allowed_roles": json.dumps(list(roles)),
        "access_policy_configured": True,
    }


def make_document(content, owner_id="alice", distance=0.1, roles=()):
    return {
        "content": content,
        "metadata": make_metadata(owner_id, roles),
        "distance": distance,
    }


@pytest.fixture
def environment(monkeypatch, tmp_path):
    """Load the real vector store with ChromaDB imports isolated."""

    chromadb = types.ModuleType("chromadb")
    chromadb.PersistentClient = MagicMock()

    chroma_config = types.ModuleType("chromadb.config")

    class FakeChromaSettings:
        def __init__(self, **kwargs):
            self.values = kwargs

    chroma_config.Settings = FakeChromaSettings

    monkeypatch.setitem(sys.modules, "chromadb", chromadb)
    monkeypatch.setitem(sys.modules, "chromadb.config", chroma_config)

    module = importlib.import_module("app.retrieval.chroma_store")

    from app.core.config import Settings
    from app.security.authorization import UserPrincipal

    def create_store(documents, reranker=None, **overrides):
        values = {
            "chroma_persist_directory": str(tmp_path / "chroma"),
            "chroma_collection_name": "reranker_test",
            "embedding_dimension": 3,
            "relevance_threshold": 0.50,
            "retrieval_top_k": 5,
            "local_reranker_score_threshold": 0.0,
        }
        values.update(overrides)

        settings = Settings(_env_file=None, **values)
        collection = FakeCollection(documents)

        store = module.ChromaVectorStore(
            embedding_provider=FakeEmbeddings(),
            settings=settings,
            reranker=reranker,
            client=FakeClient(collection),
        )

        return store

    return {
        "create_store": create_store,
        "UserPrincipal": UserPrincipal,
        "VectorStoreError": module.VectorStoreError,
    }


def test_unauthorized_content_never_reaches_reranker(environment):
    reranker = FakeReranker(scores=[2.0])

    store = environment["create_store"](
        [
            make_document("Alice authorized passage.", owner_id="alice"),
            make_document("Mallory confidential passage.", owner_id="mallory"),
        ],
        reranker=reranker,
    )

    results = store.search(
        "Find relevant information",
        environment["UserPrincipal"](user_id="alice"),
    )

    assert reranker.received_passages == ["Alice authorized passage."]
    assert len(results) == 1
    assert results[0].content == "Alice authorized passage."
    assert all("Mallory" not in item.content for item in results)


def test_reranker_orders_authorized_results_by_score(environment):
    reranker = FakeReranker(scores=[0.1, 4.0, 2.0])

    store = environment["create_store"](
        [
            make_document("First passage."),
            make_document("Second passage."),
            make_document("Third passage."),
        ],
        reranker=reranker,
    )

    results = store.search(
        "Find relevant information",
        environment["UserPrincipal"](user_id="alice"),
    )

    assert [item.content for item in results] == [
        "Second passage.",
        "Third passage.",
        "First passage.",
    ]
    assert [item.relevance_score for item in results] == pytest.approx([4.0, 2.0, 0.1])


def test_threshold_is_applied_to_reranker_scores(environment):
    reranker = FakeReranker(scores=[-0.1, -2.0])

    store = environment["create_store"](
        [
            make_document("First passage."),
            make_document("Second passage."),
        ],
        reranker=reranker,
    )

    results = store.search(
        "Find relevant information",
        environment["UserPrincipal"](user_id="alice"),
    )

    assert results == []
    assert len(reranker.received_passages) == 2


def test_top_k_is_applied_after_reranking(environment):
    reranker = FakeReranker(scores=[1.0, 5.0, 3.0])

    store = environment["create_store"](
        [
            make_document("First passage."),
            make_document("Second passage."),
            make_document("Third passage."),
        ],
        reranker=reranker,
    )

    results = store.search(
        "Find relevant information",
        environment["UserPrincipal"](user_id="alice"),
        top_k=2,
    )

    assert [item.content for item in results] == [
        "Second passage.",
        "Third passage.",
    ]


@pytest.mark.parametrize(
    "scores",
    [
        [float("nan"), 1.0],
        [float("inf"), 1.0],
        ["malformed", 1.0],
        [True, 1.0],
        [],
        [1.0],
        [1.0, 2.0, 3.0],
        (1.0, 2.0),
    ],
)
def test_invalid_reranker_scores_fall_back_to_cosine(
    environment,
    scores,
    caplog,
):
    documents = [
        make_document("First passage.", distance=0.1),
        make_document("Second passage.", distance=0.2),
    ]
    for index, document in enumerate(documents):
        document["metadata"]["chunk_id"] = f"chunk-{index}"

    reranker = FakeReranker(scores=scores)

    store = environment["create_store"](
        documents,
        reranker=reranker,
    )

    results = store.search(
        "Find relevant information",
        environment["UserPrincipal"](user_id="alice"),
    )

    assert [item.content for item in results] == ["First passage.", "Second passage."]
    assert [item.relevance_score for item in results] == pytest.approx([0.9, 0.8])
    assert "using cosine retrieval fallback" in caplog.text


def test_reranker_failure_falls_back_to_authorized_cosine_results(
    environment,
    caplog,
):
    from app.retrieval.local_reranker import RerankerError

    documents = [
        make_document("First passage.", distance=0.1),
        make_document("Second passage.", distance=0.2),
        make_document("Below threshold passage.", distance=0.8),
        make_document(
            "Mallory private passage.",
            owner_id="mallory",
            distance=0.0,
        ),
    ]
    for index, document in enumerate(documents):
        document["metadata"]["chunk_id"] = f"chunk-{index}"

    reranker = FakeReranker(error=RerankerError("simulated inference failure"))

    store = environment["create_store"](
        documents,
        reranker=reranker,
        relevance_threshold=0.50,
    )

    results = store.search(
        "Find relevant information",
        environment["UserPrincipal"](user_id="alice"),
    )

    assert [item.content for item in results] == ["First passage.", "Second passage."]
    assert [item.relevance_score for item in results] == pytest.approx([0.9, 0.8])
    assert "using cosine retrieval fallback" in caplog.text
    assert "error_type=RerankerError" in caplog.text
    assert all("Mallory" not in item.content for item in results)
    assert all("Mallory" not in passage for passage in reranker.received_passages)


def test_cosine_threshold_path_remains_active_without_reranker(environment):
    store = environment["create_store"](
        [
            make_document("Relevant passage.", distance=0.1),
            make_document("Weak passage.", distance=0.8),
        ],
        reranker=None,
    )

    results = store.search(
        "Find relevant information",
        environment["UserPrincipal"](user_id="alice"),
    )

    assert len(results) == 1
    assert results[0].content == "Relevant passage."
    assert results[0].relevance_score == pytest.approx(0.9)


def test_candidate_threshold_accepts_relevant_negative_score(environment):
    reranker = FakeReranker(scores=[-0.79411])

    store = environment["create_store"](
        [make_document("Relevant operating hours passage.")],
        reranker=reranker,
        local_reranker_score_threshold=-1.5,
    )

    results = store.search(
        "What are the operating hours?",
        environment["UserPrincipal"](user_id="alice"),
    )

    assert len(results) == 1
    assert results[0].relevance_score == pytest.approx(-0.79411)


def test_candidate_threshold_rejects_unanswerable_score(environment):
    reranker = FakeReranker(scores=[-1.76677])

    store = environment["create_store"](
        [make_document("Unrelated passage.")],
        reranker=reranker,
        local_reranker_score_threshold=-1.5,
    )

    results = store.search(
        "How many employees work here?",
        environment["UserPrincipal"](user_id="alice"),
    )

    assert results == []


def test_candidate_threshold_accepts_score_above_boundary(environment):
    reranker = FakeReranker(scores=[-1.49999])

    store = environment["create_store"](
        [make_document("Relevant passage.")],
        reranker=reranker,
        local_reranker_score_threshold=-1.5,
    )

    results = store.search(
        "Find relevant information",
        environment["UserPrincipal"](user_id="alice"),
    )

    assert len(results) == 1


def test_candidate_threshold_rejects_score_below_boundary(environment):
    reranker = FakeReranker(scores=[-1.50001])

    store = environment["create_store"](
        [make_document("Unrelated passage.")],
        reranker=reranker,
        local_reranker_score_threshold=-1.5,
    )

    results = store.search(
        "Find relevant information",
        environment["UserPrincipal"](user_id="alice"),
    )

    assert results == []


def test_role_authorized_passage_can_be_reranked(environment):
    reranker = FakeReranker(scores=[1.5])

    store = environment["create_store"](
        [
            make_document(
                "Reader role authorized passage.",
                owner_id="bob",
                roles=("reader",),
            )
        ],
        reranker=reranker,
    )

    results = store.search(
        "Find relevant information",
        environment["UserPrincipal"](
            user_id="alice",
            roles=("reader",),
        ),
    )

    assert reranker.received_passages == ["Reader role authorized passage."]
    assert len(results) == 1


def test_unauthenticated_principal_does_not_call_reranker(environment):
    reranker = FakeReranker(scores=[2.0])

    store = environment["create_store"](
        [make_document("Authorized passage.")],
        reranker=reranker,
    )

    results = store.search(
        "Find relevant information",
        environment["UserPrincipal"](
            user_id="alice",
            is_authenticated=False,
        ),
    )

    assert results == []
    assert reranker.received_passages is None

def test_low_cosine_candidate_reaches_reranker_when_enabled(environment):
    reranker = FakeReranker(scores=[2.0])

    store = environment["create_store"](
        [make_document("Weak similarity passage.", distance=0.8)],
        reranker=reranker,
        relevance_threshold=0.50,
        local_reranker_min_relevance_score=0.30,
        local_reranker_score_threshold=0.0,
    )

    results = store.search(
        "Find relevant information",
        environment["UserPrincipal"](user_id="alice"),
    )

    assert reranker.received_passages == ["Weak similarity passage."]
    assert len(results) == 1
    assert results[0].content == "Weak similarity passage."

def test_borderline_candidate_reaches_reranker(environment):
    reranker = FakeReranker(scores=[1.0])

    store = environment["create_store"](
        [make_document("Atlas retains supplier assessments for 7 years.", distance=0.65)],
        reranker=reranker,
        relevance_threshold=0.40,
        local_reranker_min_relevance_score=0.30,
        local_reranker_score_threshold=0.0,
    )

    results = store.search(
        "What is the Atlas archive retention period?",
        environment["UserPrincipal"](user_id="alice"),
    )

    assert reranker.received_passages == [
        "Atlas retains supplier assessments for 7 years."
    ]
    assert len(results) == 1


def test_format_reranker_passage_strips_running_headers_and_preserves_body():
    from app.retrieval.chroma_store import _format_reranker_passage

    content = (
        "ENTERPRISE POLICY HANDBOOK    SECURITY CONTROLS STANDARD\n"
        "________________________________________________________\n"
        "CHAPTER THREE   PAGE 42\n"
        "This publication is available free of charge from: https://example.org/policy\n"
        "\n"
        "POL-9 INCIDENT RESPONSE\n"
        "Teams must triage critical alerts within 15 minutes."
    )
    formatted = _format_reranker_passage(content, {"source": "policy_standard.pdf"})

    assert formatted.startswith("Document: policy standard\n")
    assert "ENTERPRISE POLICY HANDBOOK" not in formatted
    assert "CHAPTER THREE" not in formatted
    assert "https://example.org/policy" not in formatted
    assert "POL-9 INCIDENT RESPONSE" in formatted
    assert "Teams must triage critical alerts within 15 minutes." in formatted


def test_format_reranker_passage_falls_back_when_chunk_is_header_only():
    from app.retrieval.chroma_store import _format_reranker_passage

    header_only = (
        "________________________________________________________\n"
        "CHAPTER THREE   PAGE 42\n"
        "This publication is available free of charge from: https://example.org/policy"
    )
    formatted = _format_reranker_passage(header_only, {})

    assert formatted == header_only


def test_reranker_receives_header_stripped_passage_without_mutating_result(environment):
    raw_content = (
        "ENTERPRISE POLICY HANDBOOK    SECURITY CONTROLS STANDARD\n"
        "________________________________________________________\n"
        "CHAPTER THREE   PAGE 42\n"
        "This publication is available free of charge from: https://example.org/policy\n"
        "\n"
        "POL-9 INCIDENT RESPONSE\n"
        "Teams must triage critical alerts within 15 minutes."
    )
    reranker = FakeReranker(scores=[3.5])
    doc = make_document(raw_content)
    doc["metadata"]["page_number"] = 42
    store = environment["create_store"](
        [doc],
        reranker=reranker,
    )

    results = store.search(
        "What does POL-9 Incident Response require?",
        environment["UserPrincipal"](user_id="alice"),
    )

    assert len(results) == 1
    assert len(reranker.received_passages) == 1
    scored_passage = reranker.received_passages[0]
    assert "ENTERPRISE POLICY HANDBOOK" not in scored_passage
    assert "CHAPTER THREE" not in scored_passage
    assert "https://example.org/policy" not in scored_passage
    assert "POL-9 INCIDENT RESPONSE" in scored_passage
    # Stored/returned chunk text and page metadata must remain completely unmodified.
    assert results[0].content == raw_content
    assert results[0].metadata["page_number"] == 42
