"""Integration tests for authorized semantic retrieval."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.ingestion.chunker import DocumentChunk
from app.ingestion.security import DocumentSecurityMetadata
from app.main import app
from app.retrieval.chroma_store import ChromaVectorStore
from app.security.authorization import UserPrincipal

DIMENSION = 2048


class FakeEmbeddings:
    """Deterministic local embeddings; no external API calls."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector() for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector()

    @staticmethod
    def _vector() -> list[float]:
        return [1.0] + [0.0] * (DIMENSION - 1)


class FakeValidator:
    """Return a controlled principal for integration tests."""

    def __init__(self, principal: UserPrincipal) -> None:
        self.principal = principal
        self.tokens: list[str] = []

    def validate(self, token: str) -> UserPrincipal:
        self.tokens.append(token)
        return self.principal


class FakeReranker:
    def score(self, query: str, passages: list[str]) -> list[float]:
        return [2.5] * len(passages)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        embedding_external_data_enabled=True,
        entra_tenant_id="1ce6a90f-99c9-4afe-af70-a88ea8b01bd6",
        entra_api_client_id="bd3f09d3-d84a-4b29-8555-61a9250cb460",
        entra_frontend_client_id="8fe01c76-71af-4761-a51f-21931292f8fa",
        embedding_dimension=DIMENSION,
        chroma_persist_directory=tmp_path / "chroma",
        chroma_collection_name="retrieval_api_test",
        retrieval_top_k=5,
        relevance_threshold=0.50,
    )


@pytest.fixture
def store(settings: Settings) -> ChromaVectorStore:
    return ChromaVectorStore(
        embedding_provider=FakeEmbeddings(),
        settings=settings,
    )


@pytest.fixture
def client(settings: Settings, store: ChromaVectorStore):
    previous_settings = getattr(app.state, "settings", None)
    previous_service = getattr(app.state, "retrieval_service", None)
    previous_validator = getattr(app.state, "entra_token_validator", None)

    app.state.settings = settings
    app.state.retrieval_service = store
    app.state.entra_token_validator = None

    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        app.state.settings = previous_settings
        app.state.retrieval_service = previous_service
        app.state.entra_token_validator = previous_validator


def seed_document(store: ChromaVectorStore) -> None:
    content = "Enterprise security policy and knowledge retrieval."

    security = DocumentSecurityMetadata(
        classification="internal",
        owner_id="document-owner",
        department="engineering",
        allowed_roles=("knowledge-reader",),
    )

    metadata = {
        "document_id": "document-123",
        "source": "security-policy.md",
        "file_type": "markdown",
        "chunk_id": "chunk-123",
        "chunk_index": 0,
        "chunk_count": 1,
        "chunk_size": len(content),
        "page_number": 1,
        **security.to_metadata(policy_configured=True),
    }

    store.add_chunks([DocumentChunk(content=content, metadata=metadata)])


def authenticate(client: TestClient, principal: UserPrincipal) -> None:
    """Install a fake token validator and send a bearer token."""

    app.state.entra_token_validator = FakeValidator(principal)
    client.headers.update({"Authorization": "Bearer retrieval-test-token"})


def test_missing_principal_is_rejected(client: TestClient) -> None:
    response = client.post(
        "/retrieval/search",
        json={"query": "security policy"},
    )

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


def test_matching_role_can_retrieve_document(
    client: TestClient,
    store: ChromaVectorStore,
    monkeypatch,
) -> None:
    seed_document(store)
    authenticate(
        client,
        UserPrincipal(
            user_id="employee-1",
            roles=("knowledge-reader",),
        ),
    )

    response = client.post(
        "/retrieval/search",
        json={"query": "security policy"},
    )

    assert response.status_code == 200

    data = response.json()
    assert data["status"] == "success"
    assert data["results_count"] == 1
    assert data["results"][0]["document_id"] == "document-123"
    assert data["results"][0]["source"] == "security-policy.md"
    assert data["results"][0]["page_number"] == 1
    assert data["results"][0]["relevance_score"] >= 0.50


def test_search_api_serializes_the_reranker_score(
    client: TestClient,
    store: ChromaVectorStore,
    monkeypatch,
) -> None:
    seed_document(store)
    monkeypatch.setattr(store, "reranker", FakeReranker())
    authenticate(
        client,
        UserPrincipal(
            user_id="employee-1",
            roles=("knowledge-reader",),
        ),
    )

    response = client.post(
        "/retrieval/search",
        json={"query": "security policy"},
    )

    assert response.status_code == 200
    assert response.json()["results"][0]["relevance_score"] == pytest.approx(2.5)


def test_unrelated_user_receives_no_document_chunks(
    client: TestClient,
    store: ChromaVectorStore,
    monkeypatch,
) -> None:
    seed_document(store)
    authenticate(
        client,
        UserPrincipal(
            user_id="unrelated-user",
            roles=("guest",),
        ),
    )

    response = client.post(
        "/retrieval/search",
        json={"query": "security policy"},
    )

    assert response.status_code == 200
    assert response.json()["results"] == []
    assert response.json()["results_count"] == 0


def test_document_owner_can_retrieve_document(
    client: TestClient,
    store: ChromaVectorStore,
    monkeypatch,
) -> None:
    seed_document(store)
    authenticate(
        client,
        UserPrincipal(user_id="document-owner"),
    )

    response = client.post(
        "/retrieval/search",
        json={"query": "security policy"},
    )

    assert response.status_code == 200
    assert response.json()["results_count"] == 1


def test_unauthenticated_principal_is_rejected(
    client: TestClient,
    monkeypatch,
) -> None:
    authenticate(
        client,
        UserPrincipal(
            user_id="employee-1",
            is_authenticated=False,
        ),
    )

    response = client.post(
        "/retrieval/search",
        json={"query": "security policy"},
    )

    assert response.status_code == 401


def test_empty_query_is_rejected(
    client: TestClient,
    monkeypatch,
) -> None:
    authenticate(client, UserPrincipal(user_id="employee-1"))

    response = client.post(
        "/retrieval/search",
        json={"query": "   "},
    )

    assert response.status_code == 422


@pytest.mark.parametrize("top_k", [0, -1, 21, 100])
def test_invalid_top_k_is_rejected(
    client: TestClient,
    monkeypatch,
    top_k: int,
) -> None:
    authenticate(client, UserPrincipal(user_id="employee-1"))

    response = client.post(
        "/retrieval/search",
        json={"query": "security policy", "top_k": top_k},
    )

    assert response.status_code == 422


def test_client_cannot_supply_identity_or_roles(
    client: TestClient,
) -> None:
    authenticate(client, UserPrincipal(user_id="employee-1"))

    response = client.post(
        "/retrieval/search",
        json={
            "query": "security policy",
            "user_id": "document-owner",
            "roles": ["knowledge-reader"],
        },
    )

    assert response.status_code == 422


def test_response_does_not_expose_security_metadata(
    client: TestClient,
    store: ChromaVectorStore,
    monkeypatch,
) -> None:
    seed_document(store)
    authenticate(
        client,
        UserPrincipal(
            user_id="employee-1",
            roles=("knowledge-reader",),
        ),
    )

    response = client.post(
        "/retrieval/search",
        json={"query": "security policy"},
    )

    assert response.status_code == 200

    result = response.json()["results"][0]

    assert "owner_id" not in result
    assert "allowed_roles" not in result
    assert "classification" not in result
    assert "access_policy_configured" not in result


def test_external_embedding_transmission_disabled_returns_503(
    client: TestClient,
    monkeypatch,
) -> None:
    authenticate(client, UserPrincipal(user_id="employee-1"))

    app.state.settings = app.state.settings.model_copy(
        update={
            "embedding_external_data_enabled": False,
            "embedding_provider": "nvidia",
        }
    )
    app.state.retrieval_service = None

    response = client.post(
        "/retrieval/search",
        json={"query": "security policy"},
    )

    assert response.status_code == 503


def test_request_id_is_returned(
    client: TestClient,
    store: ChromaVectorStore,
    monkeypatch,
) -> None:
    seed_document(store)
    authenticate(
        client,
        UserPrincipal(
            user_id="employee-1",
            roles=("knowledge-reader",),
        ),
    )

    response = client.post(
        "/retrieval/search",
        headers={"X-Request-ID": "retrieval-test-123"},
        json={"query": "security policy"},
    )

    assert response.status_code == 200
    assert response.json()["request_id"] == "retrieval-test-123"
    assert response.headers["X-Request-ID"] == "retrieval-test-123"


def test_retrieval_endpoint_is_registered_in_openapi(
    client: TestClient,
) -> None:
    response = client.get("/openapi.json")

    assert response.status_code == 200
    assert "/retrieval/search" in response.json()["paths"]


# ---------------------------------------------------------------------------
# Grounded RAG answer endpoint tests
# ---------------------------------------------------------------------------


def test_ask_requires_authentication(client: TestClient) -> None:
    response = client.post(
        "/retrieval/ask",
        json={"query": "What does the security policy say?"},
    )

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


def test_ask_external_llm_transmission_disabled_returns_503(
    client: TestClient,
    monkeypatch,
) -> None:
    from app.api.routes import retrieval as retrieval_route

    authenticate(client, UserPrincipal(user_id="document-owner"))

    app.state.settings = app.state.settings.model_copy(update={"llm_external_data_enabled": False})

    def unexpected_model_call(settings):
        raise AssertionError("LLM must not be initialized when transmission is disabled.")

    monkeypatch.setattr(
        retrieval_route,
        "build_chat_model",
        unexpected_model_call,
    )

    response = client.post(
        "/retrieval/ask",
        json={"query": "What does the security policy say?"},
    )

    assert response.status_code == 503
    assert "External LLM answer generation is disabled" in response.json()["message"]


def test_ask_returns_grounded_answer_and_sources(
    client: TestClient,
    store: ChromaVectorStore,
    monkeypatch,
) -> None:
    from app.api.routes import retrieval as retrieval_route

    seed_document(store)

    authenticate(
        client,
        UserPrincipal(
            user_id="employee-1",
            roles=("knowledge-reader",),
        ),
    )

    app.state.settings = app.state.settings.model_copy(update={"llm_external_data_enabled": True})

    monkeypatch.setattr(
        retrieval_route,
        "build_chat_model",
        lambda settings: object(),
    )

    def fake_answer(query, chunks, model):
        assert query == "What does the security policy say?"
        assert len(chunks) == 1

        return (
            "The document describes enterprise security and knowledge retrieval. [S1]",
            [
                {
                    "source_id": "S1",
                    "document_id": "document-123",
                    "source": "security-policy.md",
                    "file_type": "markdown",
                    "chunk_id": "chunk-123",
                    "page_number": 1,
                    "relevance_score": chunks[0].relevance_score,
                }
            ],
        )

    monkeypatch.setattr(
        retrieval_route,
        "generate_grounded_answer",
        fake_answer,
    )

    response = client.post(
        "/retrieval/ask",
        json={"query": "What does the security policy say?"},
    )

    assert response.status_code == 200

    data = response.json()
    assert data["status"] == "answered"
    assert data["results_count"] == 1
    assert "[S1]" in data["answer"]
    assert data["sources"][0]["document_id"] == "document-123"
    assert data["sources"][0]["source"] == "security-policy.md"
    assert data["sources"][0]["page_number"] == 1


def test_ask_does_not_call_llm_without_authorized_evidence(
    client: TestClient,
    store: ChromaVectorStore,
    monkeypatch,
) -> None:
    from app.api.routes import retrieval as retrieval_route

    seed_document(store)

    authenticate(
        client,
        UserPrincipal(
            user_id="unrelated-user",
            roles=("guest",),
        ),
    )

    app.state.settings = app.state.settings.model_copy(update={"llm_external_data_enabled": True})

    def unexpected_model_call(settings):
        raise AssertionError("LLM must not receive unauthorized document content.")

    monkeypatch.setattr(
        retrieval_route,
        "build_chat_model",
        unexpected_model_call,
    )

    response = client.post(
        "/retrieval/ask",
        json={"query": "What does the security policy say?"},
    )

    assert response.status_code == 200

    data = response.json()
    assert data["status"] == "insufficient_evidence"
    assert data["results_count"] == 0
    assert data["sources"] == []


def test_ask_returns_503_when_llm_is_not_configured(
    client: TestClient,
    store: ChromaVectorStore,
    monkeypatch,
) -> None:
    from app.api.routes import retrieval as retrieval_route
    from app.llm.provider import LLMConfigurationError

    seed_document(store)

    authenticate(
        client,
        UserPrincipal(
            user_id="employee-1",
            roles=("knowledge-reader",),
        ),
    )

    app.state.settings = app.state.settings.model_copy(update={"llm_external_data_enabled": True})

    def unavailable_model(settings):
        raise LLMConfigurationError("No configured provider.")

    monkeypatch.setattr(
        retrieval_route,
        "build_chat_model",
        unavailable_model,
    )

    response = client.post(
        "/retrieval/ask",
        json={"query": "What does the security policy say?"},
    )

    assert response.status_code == 503
    assert response.json()["message"] == "A grounded answer could not be generated."


def test_ask_rejects_client_supplied_identity(
    client: TestClient,
) -> None:
    authenticate(client, UserPrincipal(user_id="employee-1"))

    response = client.post(
        "/retrieval/ask",
        json={
            "query": "What does the security policy say?",
            "user_id": "document-owner",
            "roles": ["knowledge-reader"],
        },
    )

    assert response.status_code == 422


def test_ask_endpoint_is_registered_in_openapi(
    client: TestClient,
) -> None:
    response = client.get("/openapi.json")

    assert response.status_code == 200
    assert "/retrieval/ask" in response.json()["paths"]


def test_two_users_receive_only_their_own_documents(
    client: TestClient,
    store: ChromaVectorStore,
) -> None:
    """The API must isolate private documents belonging to different users."""
    for user_id in ("alice", "bob"):
        content = f"{user_id} confidential project information."

        security = DocumentSecurityMetadata(
            classification="internal",
            owner_id=user_id,
            department="engineering",
            allowed_roles=(),
        )

        metadata = {
            "document_id": f"{user_id}-document",
            "source": f"{user_id}-private.md",
            "file_type": "markdown",
            "chunk_id": f"{user_id}-chunk",
            "chunk_index": 0,
            "chunk_count": 1,
            "chunk_size": len(content),
            "page_number": 1,
            **security.to_metadata(policy_configured=True),
        }

        store.add_chunks([DocumentChunk(content=content, metadata=metadata)])

    authenticate(client, UserPrincipal(user_id="alice"))

    alice_response = client.post(
        "/retrieval/search",
        json={"query": "confidential project information"},
    )

    authenticate(client, UserPrincipal(user_id="bob"))

    bob_response = client.post(
        "/retrieval/search",
        json={"query": "confidential project information"},
    )

    assert alice_response.status_code == 200
    assert bob_response.status_code == 200

    assert {item["document_id"] for item in alice_response.json()["results"]} == {"alice-document"}

    assert {item["document_id"] for item in bob_response.json()["results"]} == {"bob-document"}


def test_ask_isolates_private_evidence_between_users(
    client: TestClient,
    store: ChromaVectorStore,
    monkeypatch,
) -> None:
    """Grounded answers and citations must remain user-isolated."""
    from app.api.routes import retrieval as retrieval_route

    for user_id in ("alice", "bob"):
        content = f"{user_id} confidential project information."

        security = DocumentSecurityMetadata(
            classification="internal",
            owner_id=user_id,
            department="engineering",
            allowed_roles=(),
        )

        metadata = {
            "document_id": f"{user_id}-document",
            "source": f"{user_id}-private.md",
            "file_type": "markdown",
            "chunk_id": f"{user_id}-chunk",
            "chunk_index": 0,
            "chunk_count": 1,
            "chunk_size": len(content),
            "page_number": 1,
            **security.to_metadata(policy_configured=True),
        }

        store.add_chunks([DocumentChunk(content=content, metadata=metadata)])

    app.state.settings = app.state.settings.model_copy(update={"llm_external_data_enabled": True})

    monkeypatch.setattr(
        retrieval_route,
        "build_chat_model",
        lambda settings: object(),
    )

    def fake_answer(query, chunks, model):
        assert len(chunks) == 1

        chunk = chunks[0]
        document_id = chunk.metadata["document_id"]
        expected_user = document_id.removesuffix("-document")

        assert expected_user in chunk.content
        assert chunk.content == (f"{expected_user} confidential project information.")

        return (
            f"Private information for {expected_user}. [S1]",
            [
                {
                    "source_id": "S1",
                    "document_id": document_id,
                    "source": chunk.metadata["source"],
                    "file_type": chunk.metadata["file_type"],
                    "chunk_id": chunk.metadata["chunk_id"],
                    "page_number": chunk.metadata["page_number"],
                    "relevance_score": chunk.relevance_score,
                }
            ],
        )

    monkeypatch.setattr(
        retrieval_route,
        "generate_grounded_answer",
        fake_answer,
    )

    responses = {}

    for user_id in ("alice", "bob"):
        authenticate(client, UserPrincipal(user_id=user_id))

        responses[user_id] = client.post(
            "/retrieval/ask",
            json={"query": "confidential project information"},
        )

    for user_id, response in responses.items():
        assert response.status_code == 200

        data = response.json()
        assert data["status"] == "answered"
        assert data["results_count"] == 1
        assert user_id in data["answer"]
        assert data["sources"][0]["document_id"] == (f"{user_id}-document")
        assert data["sources"][0]["source"] == (f"{user_id}-private.md")

        other_user = "bob" if user_id == "alice" else "alice"
        assert other_user not in data["answer"]
        assert all(other_user not in str(source) for source in data["sources"])


def test_extract_automatic_schema_requires_explicit_permission(
    client: TestClient,
    monkeypatch,
) -> None:
    from app.api.routes import extraction as extraction_route

    authenticate(client, UserPrincipal(user_id="employee-1"))
    app.state.settings = app.state.settings.model_copy(
        update={"extraction_schema_external_data_enabled": False}
    )

    def unexpected_generation(query, settings):
        raise AssertionError("Schema generation must remain disabled.")

    monkeypatch.setattr(
        extraction_route,
        "generate_extraction_fields",
        unexpected_generation,
    )

    response = client.post(
        "/retrieval/extract",
        json={
            "query": "Extract employee name and employee ID",
            "allow_external_processing": True,
        },
    )

    assert response.status_code == 403
    assert "Automatic extraction field generation is disabled" in response.json()["message"]


def test_extract_automatic_schema_uses_generated_fields(
    client: TestClient,
    monkeypatch,
) -> None:
    from app.api.routes import extraction as extraction_route
    from app.schemas.extraction import ExtractionField

    authenticate(client, UserPrincipal(user_id="employee-1"))
    app.state.settings = app.state.settings.model_copy(
        update={"extraction_schema_external_data_enabled": True}
    )

    def fake_generation(query, settings):
        assert query == "Extract employee name and employee ID"
        return [
            ExtractionField(name="Employee name", aliases=["employee name"]),
            ExtractionField(name="Employee ID", aliases=["employee ID"]),
        ]

    monkeypatch.setattr(
        extraction_route,
        "generate_extraction_fields",
        fake_generation,
    )

    response = client.post(
        "/retrieval/extract",
        json={
            "query": "Extract employee name and employee ID",
            "allow_external_processing": True,
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert data["schema_generation"] == "automatic"
    assert data["fields_count"] == 2
    assert data["fields_found"] == 0


def test_extract_automatic_schema_requires_request_consent(
    client: TestClient,
    monkeypatch,
) -> None:
    from app.api.routes import extraction as extraction_route

    authenticate(client, UserPrincipal(user_id="employee-1"))
    app.state.settings = app.state.settings.model_copy(
        update={"extraction_schema_external_data_enabled": True}
    )
    monkeypatch.setattr(
        extraction_route,
        "generate_extraction_fields",
        lambda *args: pytest.fail("Schema generation must not run without consent."),
    )

    response = client.post(
        "/retrieval/extract",
        json={"query": "Extract employee name and employee ID"},
    )

    assert response.status_code == 403
    assert "request consent" in response.json()["message"]


def test_extract_explicit_fields_do_not_require_llm_permission(
    client: TestClient,
    monkeypatch,
) -> None:
    from app.api.routes import extraction as extraction_route

    authenticate(client, UserPrincipal(user_id="employee-1"))
    app.state.settings = app.state.settings.model_copy(
        update={"extraction_schema_external_data_enabled": False}
    )

    def unexpected_generation(query, settings):
        raise AssertionError("Explicit fields must not call the LLM.")

    monkeypatch.setattr(
        extraction_route,
        "generate_extraction_fields",
        unexpected_generation,
    )

    response = client.post(
        "/retrieval/extract",
        json={
            "query": "Find the employee name",
            "fields": [{"name": "Employee name", "value_type": "text", "aliases": ["employee"]}],
        },
    )

    assert response.status_code == 200
    assert response.json()["schema_generation"] == "explicit"
    assert response.json()["fields_count"] == 1


def test_extract_isolates_private_documents_between_users(
    client: TestClient,
    store: ChromaVectorStore,
) -> None:
    """Structured extraction must use only the requesting user's documents."""

    for user_id in ("alice", "bob"):
        content = f"{user_id} confidential project information."

        security = DocumentSecurityMetadata(
            classification="internal",
            owner_id=user_id,
            department="engineering",
            allowed_roles=(),
        )

        metadata = {
            "document_id": f"{user_id}-document",
            "source": f"{user_id}-private.md",
            "file_type": "markdown",
            "chunk_id": f"{user_id}-chunk",
            "chunk_index": 0,
            "chunk_count": 1,
            "chunk_size": len(content),
            "page_number": 1,
            **security.to_metadata(policy_configured=True),
        }

        store.add_chunks([DocumentChunk(content=content, metadata=metadata)])

    payload = {
        "query": "confidential project information",
        "fields": [
            {
                "name": "Project information",
                "value_type": "text",
                "aliases": ["confidential project information"],
            }
        ],
    }

    responses = {}

    for user_id in ("alice", "bob"):
        authenticate(client, UserPrincipal(user_id=user_id))

        responses[user_id] = client.post(
            "/retrieval/extract",
            json=payload,
        )

    for user_id, response in responses.items():
        assert response.status_code == 200

        data = response.json()
        assert data["status"] == "complete"
        assert data["fields_found"] == 1
        assert data["results_count"] >= 1

        evidence = data["fields"][0]["evidence"]

        assert evidence
        assert {item["document_id"] for item in evidence} == {f"{user_id}-document"}

        other_user = "bob" if user_id == "alice" else "alice"

        assert all(other_user not in str(item) for item in evidence)

def test_extract_automatic_schema_searches_using_field_definitions(
    client: TestClient,
    monkeypatch,
) -> None:
    from app.api.routes import extraction as extraction_route
    from app.schemas.extraction import ExtractionField

    authenticate(client, UserPrincipal(user_id="employee-1"))
    app.state.settings = app.state.settings.model_copy(
        update={"extraction_schema_external_data_enabled": True}
    )

    captured = {"retrieval_queries": []}

    def fake_generation(query, settings):
        captured["original_query"] = query
        return [
            ExtractionField(
                name="Employee name",
                description="The employee's full name",
                aliases=["employee full name"],
            ),
            ExtractionField(
                name="Employee ID",
                description="The employee's unique identifier",
                aliases=["employee identifier"],
            ),
        ]

    class FakeService:
        def search(self, query, principal, top_k):
            captured["retrieval_queries"].append(query)
            captured["principal"] = principal
            captured["top_k"] = top_k
            return []

    monkeypatch.setattr(
        extraction_route,
        "generate_extraction_fields",
        fake_generation,
    )
    monkeypatch.setattr(
        extraction_route,
        "get_retrieval_service",
        lambda request: FakeService(),
    )

    original_query = (
        "Extract the following information from the document: "
        "the employee name and employee ID. "
        "For each item, provide supporting evidence. "
        "Do not guess or infer missing information."
    )

    response = client.post(
        "/retrieval/extract",
        json={
            "query": original_query,
            "allow_external_processing": True,
        },
    )

    assert response.status_code == 200
    assert captured["original_query"] == original_query
    assert len(captured["retrieval_queries"]) == 2
    first_query, second_query = [item.casefold() for item in captured["retrieval_queries"]]
    assert "employee name" in first_query or "the employee's full name" in first_query
    assert "employee full name" in first_query
    assert "employee id" not in first_query
    assert "employee id" in second_query or "the employee's unique identifier" in second_query
    assert "employee identifier" in second_query
    assert "employee name" not in second_query
    assert all("do not guess" not in item for item in captured["retrieval_queries"])

    assert captured["principal"].user_id == "employee-1"
    assert captured["top_k"] == 5

    data = response.json()
    assert data["schema_generation"] == "automatic"
    assert data["results_count"] == 0


def test_extract_sends_only_authorized_evidence_after_both_opt_ins(
    client: TestClient,
    store: ChromaVectorStore,
    monkeypatch,
) -> None:
    import json

    import app.llm.provider as provider_module

    content = "Enterprise security policy and knowledge retrieval."
    seed_document(store)
    private_content = "Mallory private security policy and credentials."
    private_security = DocumentSecurityMetadata(
        classification="restricted",
        owner_id="mallory",
        department="engineering",
        allowed_roles=(),
    )
    store.add_chunks(
        [
            DocumentChunk(
                content=private_content,
                metadata={
                    "document_id": "mallory-private-document",
                    "source": "mallory-private.txt",
                    "file_type": "txt",
                    "chunk_id": "mallory-private-chunk",
                    "chunk_index": 0,
                    "chunk_count": 1,
                    "chunk_size": len(private_content),
                    "page_number": 1,
                    **private_security.to_metadata(policy_configured=True),
                },
            )
        ]
    )
    app.state.settings = app.state.settings.model_copy(
        update={"llm_external_data_enabled": True}
    )
    authenticate(client, UserPrincipal(user_id="document-owner"))
    captured = {}

    class FakeModel:
        def invoke(self, messages):
            captured["messages"] = messages
            return type(
                "Response",
                (),
                {
                    "content": json.dumps(
                        {
                            "candidates": [
                                {
                                    "value": "security policy",
                                    "evidence": [
                                        {
                                            "quote": content,
                                            "evidence_index": 0,
                                        }
                                    ],
                                }
                            ]
                        }
                    )
                },
            )()

    monkeypatch.setattr(
        provider_module,
        "build_chat_model",
        lambda _settings: FakeModel(),
    )

    response = client.post(
        "/retrieval/extract",
        json={
            "query": "Find the security policy statement",
            "fields": [
                {
                    "name": "Security policy statement",
                    "aliases": ["policy statement"],
                }
            ],
            "allow_external_processing": True,
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert data["llm_assisted"] is True
    assert data["fields"][0]["value"] == "security policy"
    assert data["fields"][0]["evidence"][0]["text"] == content
    assert data["fields"][0]["evidence"][0]["document_id"] == "document-123"
    assert content in captured["messages"][1].content
    assert private_content not in captured["messages"][1].content


@pytest.mark.parametrize(
    ("endpoint", "payload"),
    [
        ("/retrieval/search", {"query": "test", "document_id": "secret-doc"}),
        ("/retrieval/ask", {"query": "test", "document_id": "secret-doc"}),
        (
            "/retrieval/extract",
            {
                "query": "Extract title",
                "fields": [{"name": "Title"}],
                "document_id": "secret-doc",
            },
        ),
    ],
)
def test_unauthorized_document_id_returns_403_across_retrieval_endpoints(
    client,
    endpoint,
    payload,
):
    from app.retrieval.chroma_store import DocumentAccessDeniedError

    class DeniedRetrieval:
        def search(self, *args, **kwargs):
            raise DocumentAccessDeniedError("denied")

        def validate_document_access(self, *args, **kwargs):
            raise DocumentAccessDeniedError("denied")

    app.state.settings = app.state.settings.model_copy(
        update={"llm_external_data_enabled": True}
    )
    app.state.retrieval_service = DeniedRetrieval()
    authenticate(client, UserPrincipal(user_id="employee-1"))

    response = client.post(endpoint, json=payload)
    assert response.status_code == 403
    assert "not authorized" in response.json()["message"].casefold()


@pytest.mark.parametrize(
    ("endpoint", "payload"),
    [
        ("/retrieval/search", {"query": "test", "document_id": "missing-doc"}),
        ("/retrieval/ask", {"query": "test", "document_id": "missing-doc"}),
        (
            "/retrieval/extract",
            {
                "query": "Extract title",
                "fields": [{"name": "Title"}],
                "document_id": "missing-doc",
            },
        ),
    ],
)
def test_missing_document_id_returns_404_across_retrieval_endpoints(
    client,
    endpoint,
    payload,
):
    from app.retrieval.chroma_store import DocumentNotFoundError

    class MissingRetrieval:
        def search(self, *args, **kwargs):
            raise DocumentNotFoundError("missing")

        def validate_document_access(self, *args, **kwargs):
            raise DocumentNotFoundError("missing")

    app.state.settings = app.state.settings.model_copy(
        update={"llm_external_data_enabled": True}
    )
    app.state.retrieval_service = MissingRetrieval()
    authenticate(client, UserPrincipal(user_id="employee-1"))

    response = client.post(endpoint, json=payload)
    assert response.status_code == 404
    assert "not found" in response.json()["message"].casefold()
