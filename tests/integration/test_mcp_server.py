"""Integration tests for authenticated MCP tool registration and access."""

import asyncio

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.tools.mcp_server import create_mcp_server


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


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
