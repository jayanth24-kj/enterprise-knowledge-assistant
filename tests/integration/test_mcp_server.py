"""Integration tests for authenticated MCP tool registration, scoping, and access."""

import asyncio
import json

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.ingestion.chunker import DocumentChunk
from app.main import app
from app.retrieval.chroma_store import ChromaVectorStore
from app.security.authorization import UserPrincipal
from app.tools.mcp_server import create_mcp_server


class FakeEntraValidator:
    def __init__(self, principal: UserPrincipal) -> None:
        self.principal = principal

    def validate(self, _token: str) -> UserPrincipal:
        return self.principal


def _mcp_call(client: TestClient, tool_name: str, arguments: dict) -> dict:
    response = client.post(
        "/mcp/",
        headers={
            "Host": "127.0.0.1:8000",
            "Authorization": "Bearer valid-test-token",
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
        },
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": tool_name,
                "arguments": arguments,
            },
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert "result" in body, body
    result = body["result"]
    if "structuredContent" in result and isinstance(result["structuredContent"], dict):
        return result["structuredContent"]
    content_text = result["content"][0]["text"]
    return json.loads(content_text)


@pytest.fixture
def client():
    original_settings = app.state.settings
    original_validator = getattr(app.state, "entra_token_validator", None)
    original_retrieval = getattr(app.state, "retrieval_service", None)
    with TestClient(app) as test_client:
        try:
            yield test_client
        finally:
            app.state.settings = original_settings
            app.state.entra_token_validator = original_validator
            app.state.retrieval_service = original_retrieval


@pytest.fixture
def isolated_store(tmp_path):
    class UnitEmbeddings:
        def embed_documents(self, texts):
            return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

        def embed_query(self, _text):
            return [1.0, 0.0, 0.0, 0.0]

    settings = Settings(
        _env_file=None,
        entra_tenant_id="tenant-1",
        entra_api_client_id="api-client-1",
        entra_frontend_client_id="spa-client-1",
        chroma_persist_directory=tmp_path / "chroma",
        chroma_collection_name="mcp_scoped_test",
        embedding_dimension=4,
        relevance_threshold=0.4,
        local_reranker_enabled=False,
        llm_external_data_enabled=False,
    )
    store = ChromaVectorStore(embedding_provider=UnitEmbeddings(), settings=settings)
    store.add_chunks(
        [
            DocumentChunk(
                content="Archive retention period is 7 years after closure.",
                metadata={
                    "chunk_id": "alice-1",
                    "document_id": "doc-alice-1",
                    "source": "alice_policy.pdf",
                    "file_type": "pdf",
                    "page_number": 7,
                    "chunk_index": 0,
                    "classification": "internal",
                    "owner_id": "alice",
                    "allowed_roles": json.dumps([]),
                    "access_policy_configured": True,
                },
            ),
            DocumentChunk(
                content="Archive retention period is 12 years for legal records.",
                metadata={
                    "chunk_id": "alice-2",
                    "document_id": "doc-alice-2",
                    "source": "alice_legal.pdf",
                    "file_type": "pdf",
                    "page_number": 3,
                    "chunk_index": 0,
                    "classification": "internal",
                    "owner_id": "alice",
                    "allowed_roles": json.dumps([]),
                    "access_policy_configured": True,
                },
            ),
            DocumentChunk(
                content="CONFIDENTIAL_BOB_SECRET retention is 99 years.",
                metadata={
                    "chunk_id": "bob-1",
                    "document_id": "doc-bob-secret",
                    "source": "bob_secret.pdf",
                    "file_type": "pdf",
                    "page_number": 1,
                    "chunk_index": 0,
                    "classification": "confidential",
                    "owner_id": "bob",
                    "allowed_roles": json.dumps([]),
                    "access_policy_configured": True,
                },
            ),
        ]
    )
    return settings, store


def _configure_app(settings: Settings, store: ChromaVectorStore, principal: UserPrincipal):
    app.state.settings = settings
    app.state.retrieval_service = store
    app.state.entra_token_validator = FakeEntraValidator(principal)


def test_mcp_server_registers_expected_tools():
    server = create_mcp_server()

    tools = asyncio.run(server.list_tools())

    assert {tool.name for tool in tools} == {
        "search_authorized_documents",
        "extract_structured_fields",
    }


def test_search_tool_exposes_expected_input_schema():
    server = create_mcp_server()
    tools = asyncio.run(server.list_tools())
    tool = next(
        item for item in tools
        if item.name == "search_authorized_documents"
    )

    assert set(tool.inputSchema["required"]) == {"query"}
    assert tool.inputSchema["properties"]["query"]["type"] == "string"
    assert tool.inputSchema["properties"]["top_k"]["type"] == "integer"
    assert tool.inputSchema["properties"]["top_k"]["default"] == 5
    assert "document_id" in tool.inputSchema["properties"]
    assert "document_id" not in tool.inputSchema["required"]


def test_extraction_tool_exposes_expected_input_schema():
    server = create_mcp_server()
    tools = asyncio.run(server.list_tools())
    tool = next(
        item for item in tools
        if item.name == "extract_structured_fields"
    )

    assert set(tool.inputSchema["required"]) == {"query", "fields"}
    assert tool.inputSchema["properties"]["query"]["type"] == "string"
    assert tool.inputSchema["properties"]["fields"]["type"] == "array"
    assert tool.inputSchema["properties"]["top_k"]["default"] == 5
    assert tool.inputSchema["properties"]["allow_external_processing"]["type"] == "boolean"
    assert tool.inputSchema["properties"]["allow_external_processing"]["default"] is False
    assert "document_id" in tool.inputSchema["properties"]
    assert "document_id" not in tool.inputSchema["required"]


@pytest.mark.parametrize("path", ["/mcp", "/mcp/"])
def test_mcp_endpoint_rejects_unauthenticated_requests(client, path):
    response = client.post(
        path,
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/list",
            "params": {},
        },
    )

    assert response.status_code == 401
    assert response.json()["error"] == "authentication_required"
    assert response.headers["www-authenticate"] == "Bearer"


def test_mcp_search_supports_unscoped_and_authorized_document_scoping(client, isolated_store):
    settings, store = isolated_store
    _configure_app(settings, store, UserPrincipal(user_id="alice"))

    # Backward-compatible unscoped search returns both Alice docs and never Bob's secret.
    unscoped = _mcp_call(
        client,
        "search_authorized_documents",
        {"query": "archive retention", "top_k": 5},
    )
    assert unscoped["status"] == "success"
    assert {r["document_id"] for r in unscoped["results"]} == {"doc-alice-1", "doc-alice-2"}
    assert "CONFIDENTIAL_BOB_SECRET" not in json.dumps(unscoped)

    # Scoped search restricts strictly to doc-alice-1 and strips policy metadata.
    scoped = _mcp_call(
        client,
        "search_authorized_documents",
        {"query": "archive retention", "top_k": 5, "document_id": "doc-alice-1"},
    )
    assert scoped["status"] == "success"
    assert scoped["results_count"] == 1
    assert scoped["results"][0]["document_id"] == "doc-alice-1"
    for forbidden_key in (
        "owner_id",
        "allowed_roles",
        "access_policy_configured",
        "classification",
    ):
        assert forbidden_key not in scoped["results"][0]


def test_mcp_extraction_supports_document_scoping_and_preserves_unscoped_conflicts(
    client,
    isolated_store,
):
    settings, store = isolated_store
    _configure_app(settings, store, UserPrincipal(user_id="alice"))

    fields = [{"name": "Archive retention", "value_type": "text", "aliases": ["archive retention"]}]

    # Unscoped extraction sees both Alice docs and detects the conflict (without Bob's doc).
    unscoped = _mcp_call(
        client,
        "extract_structured_fields",
        {"query": "Archive retention", "fields": fields, "top_k": 5},
    )
    assert unscoped["status"] == "conflict"
    assert "CONFIDENTIAL_BOB_SECRET" not in json.dumps(unscoped)

    # Scoped extraction restricts strictly to doc-alice-1 with no conflict and page 7 attribution.
    scoped = _mcp_call(
        client,
        "extract_structured_fields",
        {
            "query": "Archive retention",
            "fields": fields,
            "top_k": 5,
            "document_id": "doc-alice-1",
        },
    )
    assert scoped["status"] == "complete"
    assert scoped["fields_found"] == 1
    assert scoped["conflicting_fields_count"] == 0
    assert scoped["fields"][0]["evidence"][0]["document_id"] == "doc-alice-1"
    assert scoped["fields"][0]["evidence"][0]["page_number"] == 7
    assert "doc-alice-2" not in json.dumps(scoped)
    assert "CONFIDENTIAL_BOB_SECRET" not in json.dumps(scoped)


def test_mcp_rejects_unauthorized_and_missing_document_ids(client, isolated_store):
    settings, store = isolated_store
    _configure_app(settings, store, UserPrincipal(user_id="alice"))

    fields = [{"name": "Archive retention", "value_type": "text"}]

    denied_search = _mcp_call(
        client,
        "search_authorized_documents",
        {"query": "retention", "document_id": "doc-bob-secret"},
    )
    assert denied_search["status"] == "forbidden"
    assert denied_search["error"] == "access_denied"
    assert denied_search["results_count"] == 0
    assert "CONFIDENTIAL_BOB_SECRET" not in json.dumps(denied_search)

    denied_extract = _mcp_call(
        client,
        "extract_structured_fields",
        {"query": "retention", "fields": fields, "document_id": "doc-bob-secret"},
    )
    assert denied_extract["status"] == "forbidden"
    assert denied_extract["error"] == "access_denied"
    assert denied_extract["results_count"] == 0
    assert "CONFIDENTIAL_BOB_SECRET" not in json.dumps(denied_extract)

    missing_search = _mcp_call(
        client,
        "search_authorized_documents",
        {"query": "retention", "document_id": "nonexistent-doc"},
    )
    assert missing_search["status"] == "not_found"
    assert missing_search["error"] == "document_not_found"
    assert missing_search["results_count"] == 0

    missing_extract = _mcp_call(
        client,
        "extract_structured_fields",
        {"query": "retention", "fields": fields, "document_id": "nonexistent-doc"},
    )
    assert missing_extract["status"] == "not_found"
    assert missing_extract["error"] == "document_not_found"
    assert missing_extract["results_count"] == 0


def test_mcp_rejects_oversized_document_id(client, isolated_store):
    settings, store = isolated_store
    _configure_app(settings, store, UserPrincipal(user_id="alice"))

    bad_id = "x" * 257
    response = client.post(
        "/mcp/",
        headers={
            "Host": "127.0.0.1:8000",
            "Authorization": "Bearer valid-test-token",
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
        },
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "search_authorized_documents",
                "arguments": {"query": "retention", "document_id": bad_id},
            },
        },
    )
    assert response.status_code == 200
    result = response.json()["result"]
    assert result.get("isError") is True
