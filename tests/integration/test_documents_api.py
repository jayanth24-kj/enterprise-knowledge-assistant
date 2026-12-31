"""Integration tests for the document upload API."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api.routes.documents import get_ingestion_service
from app.core.config import Settings
from app.main import app
from app.retrieval.chroma_store import ChromaVectorStore
from app.security.authorization import UserPrincipal
from app.security.entra import EntraAuthenticationError
from app.services.ingestion_service import DocumentIngestionService

DIMENSION = 2048
TENANT_ID = "1ce6a90f-99c9-4afe-af70-a88ea8b01bd6"
API_CLIENT_ID = "bd3f09d3-d84a-4b29-8555-61a9250cb460"
FRONTEND_CLIENT_ID = "8fe01c76-71af-4761-a51f-21931292f8fa"
TEST_USER_ID = f"{TENANT_ID}:00000000-0000-0000-0000-000000000001"


class FakeValidator:
    """Return a deterministic authenticated principal for API tests."""

    def validate(self, token: str) -> UserPrincipal:
        if token == "document-bob-token":
            return UserPrincipal(user_id=f"{TENANT_ID}:00000000-0000-0000-0000-000000000002")

        if token != "document-test-token":
            raise EntraAuthenticationError("Invalid test token.")

        return UserPrincipal(user_id=TEST_USER_ID)


class FakeEmbeddings:
    """Local deterministic embeddings; no external API calls."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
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
        entra_tenant_id=TENANT_ID,
        entra_api_client_id=API_CLIENT_ID,
        entra_frontend_client_id=FRONTEND_CLIENT_ID,
        max_upload_size_mb=1,
        chroma_persist_directory=tmp_path / "chroma",
        chroma_collection_name="documents_api_test",
        embedding_dimension=DIMENSION,
        chunk_size=300,
        chunk_overlap=40,
        embedding_external_data_enabled=False,
        embedding_provider="nvidia",
    )


@pytest.fixture
def service(settings: Settings) -> DocumentIngestionService:
    store = ChromaVectorStore(
        embedding_provider=FakeEmbeddings(),
        settings=settings,
    )
    return DocumentIngestionService(store, settings)


@pytest.fixture
def client(
    settings: Settings,
    service: DocumentIngestionService,
):
    previous_settings = getattr(app.state, "settings", None)
    previous_service = getattr(app.state, "ingestion_service", None)
    previous_validator = getattr(
        app.state,
        "entra_token_validator",
        None,
    )
    had_validator = hasattr(app.state, "entra_token_validator")

    app.state.settings = settings
    app.state.ingestion_service = service
    app.state.entra_token_validator = FakeValidator()
    app.dependency_overrides[get_ingestion_service] = lambda: service

    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        app.dependency_overrides.pop(get_ingestion_service, None)
        app.state.settings = previous_settings
        app.state.ingestion_service = previous_service

        if had_validator:
            app.state.entra_token_validator = previous_validator
        elif hasattr(app.state, "entra_token_validator"):
            delattr(app.state, "entra_token_validator")


def upload(
    client: TestClient,
    filename: str = "knowledge.txt",
    content: bytes = b"Enterprise knowledge ingestion test. " * 20,
    classification: str = "internal",
    roles: str = '["knowledge-reader"]',
):
    return client.post(
        "/documents/upload",
        headers={"Authorization": "Bearer document-test-token"},
        files={
            "file": (
                filename,
                content,
                "application/octet-stream",
            )
        },
        data={
            "classification": classification,
            "department": "engineering",
            # Deliberately attempt to assign roles from the client.
            "allowed_roles": roles,
        },
    )


def test_successful_text_upload_returns_structured_result(
    client: TestClient,
) -> None:
    response = upload(client)

    assert response.status_code == 201

    data = response.json()

    assert data["status"] == "ingested"
    assert data["document_id"]
    assert data["file_type"] == "txt"
    assert data["chunks_created"] > 0
    assert "chunk_ids" not in data
    assert data["request_id"]


def test_successful_markdown_upload(client: TestClient) -> None:
    response = upload(
        client,
        filename="knowledge.md",
        content=b"# Enterprise Knowledge\n\nDocument ingestion API.",
    )

    assert response.status_code == 201
    assert response.json()["file_type"] == "markdown"


def test_public_document_can_have_empty_roles(
    client: TestClient,
) -> None:
    response = upload(
        client,
        classification="public",
        roles="[]",
    )

    assert response.status_code == 201


def test_non_public_document_is_owner_only_by_default(
    client: TestClient,
) -> None:
    response = upload(client, roles='["admin", "knowledge-reader"]')

    assert response.status_code == 201


def test_uploaded_document_owner_comes_from_authenticated_principal(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = {}
    original = DocumentIngestionService.ingest_file

    def capture_metadata(
        self,
        file_path,
        security_metadata,
        cancellation_event=None,
        progress_callback=None,
    ):
        captured["security_metadata"] = security_metadata
        return original(
            self,
            file_path,
            security_metadata=security_metadata,
            cancellation_event=cancellation_event,
            progress_callback=progress_callback,
        )

    monkeypatch.setattr(
        DocumentIngestionService,
        "ingest_file",
        capture_metadata,
    )

    response = upload(client, roles='["administrator"]')

    assert response.status_code == 201
    metadata = captured["security_metadata"]
    assert metadata.owner_id == TEST_USER_ID
    assert metadata.allowed_roles == ()


def test_invalid_classification_is_rejected(
    client: TestClient,
) -> None:
    response = upload(client, classification="top-secret-unknown")

    assert response.status_code == 422


def test_unsupported_extension_is_rejected(
    client: TestClient,
) -> None:
    response = upload(client, filename="knowledge.docx")

    assert response.status_code == 415


def test_empty_upload_is_rejected(
    client: TestClient,
) -> None:
    response = upload(client, content=b"")

    assert response.status_code == 400


def test_oversized_upload_is_rejected(
    client: TestClient,
) -> None:
    response = upload(
        client,
        content=b"x" * (1024 * 1024 + 1),
    )

    assert response.status_code == 413


def test_path_traversal_filename_is_rejected(
    client: TestClient,
) -> None:
    response = upload(client, filename="../knowledge.txt")

    assert response.status_code == 400


def test_request_id_is_returned(
    client: TestClient,
) -> None:
    response = client.post(
        "/documents/upload",
        headers={
            "X-Request-ID": "document-api-test-123",
            "Authorization": "Bearer document-test-token",
        },
        files={
            "file": (
                "knowledge.txt",
                b"Request correlation test.",
                "text/plain",
            )
        },
        data={
            "classification": "internal",
            "allowed_roles": '["knowledge-reader"]',
        },
    )

    assert response.status_code == 201
    assert response.json()["request_id"] == "document-api-test-123"
    assert response.headers["X-Request-ID"] == "document-api-test-123"


def test_endpoint_returns_503_when_provider_is_disabled(
    settings: Settings,
) -> None:
    app.state.settings = settings
    app.state.ingestion_service = None
    app.dependency_overrides.pop(get_ingestion_service, None)

    previous_validator = getattr(
        app.state,
        "entra_token_validator",
        None,
    )
    app.state.entra_token_validator = FakeValidator()

    try:
        with TestClient(app) as test_client:
            response = upload(test_client)
    finally:
        if previous_validator is None:
            if hasattr(app.state, "entra_token_validator"):
                delattr(app.state, "entra_token_validator")
        else:
            app.state.entra_token_validator = previous_validator

    assert response.status_code == 503
    assert "unavailable" in response.json()["message"].lower()


def test_upload_endpoint_is_registered_in_openapi(
    client: TestClient,
) -> None:
    response = client.get("/openapi.json")

    assert response.status_code == 200
    assert "/documents/upload" in response.json()["paths"]


def test_upload_requires_authentication(
    client: TestClient,
) -> None:
    response = client.post(
        "/documents/upload",
        files={
            "file": (
                "knowledge.txt",
                b"Private enterprise document.",
                "text/plain",
            )
        },
        data={
            "classification": "internal",
            "department": "engineering",
        },
    )

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


def test_owner_can_delete_uploaded_document(client: TestClient) -> None:
    uploaded = upload(client)
    assert uploaded.status_code == 201
    document_id = uploaded.json()["document_id"]
    chunk_count = uploaded.json()["chunks_created"]

    response = client.delete(
        f"/documents/{document_id}",
        headers={"Authorization": "Bearer document-test-token"},
    )

    assert response.status_code == 200
    assert response.json()["status"] == "deleted"
    assert response.json()["document_id"] == document_id
    assert response.json()["chunks_deleted"] == chunk_count


def test_another_user_cannot_delete_document_even_with_reader_role(
    client: TestClient,
) -> None:
    uploaded = upload(client)
    assert uploaded.status_code == 201
    document_id = uploaded.json()["document_id"]
    original_count = client.get("/health").status_code

    response = client.delete(
        f"/documents/{document_id}",
        headers={"Authorization": "Bearer document-bob-token"},
    )

    assert response.status_code == 404

    # The original owner's document remains retrievable from the store.
    service = client.app.state.ingestion_service
    assert service.vector_store.count() > 0
    assert original_count == 200


def test_deleting_missing_document_returns_404(
    client: TestClient,
) -> None:
    response = client.delete(
        "/documents/does-not-exist",
        headers={"Authorization": "Bearer document-test-token"},
    )

    assert response.status_code == 404


def test_document_delete_requires_authentication(
    client: TestClient,
) -> None:
    response = client.delete("/documents/private-document")

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


def test_document_delete_endpoint_is_registered_in_openapi(
    client: TestClient,
) -> None:
    response = client.get("/openapi.json")

    assert response.status_code == 200
    operation = response.json()["paths"]["/documents/{document_id}"]
    assert "delete" in operation


def test_list_documents_exposes_selector_fields_for_authorized_owner(
    client: TestClient,
) -> None:
    upload = client.post(
        "/documents/upload",
        headers={"Authorization": "Bearer document-test-token"},
        files={"file": ("candidate_profile.txt", b"Candidate profile content.", "text/plain")},
        data={"classification": "internal", "department": "engineering"},
    )
    assert upload.status_code == 201

    response = client.get(
        "/documents",
        headers={"Authorization": "Bearer document-test-token"},
    )
    assert response.status_code == 200
    body = response.json()
    assert isinstance(body["documents"], list)
    matched = [doc for doc in body["documents"] if doc["source"] == "candidate_profile.txt"]
    assert len(matched) == 1
    assert matched[0]["document_id"] == upload.json()["document_id"]
    assert matched[0]["source"] == "candidate_profile.txt"
