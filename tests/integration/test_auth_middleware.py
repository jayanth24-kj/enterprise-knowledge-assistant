"""Integration tests for protected-route Entra authentication middleware."""

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.security.authorization import UserPrincipal
from app.security.entra import (
    EntraAuthenticationError,
    EntraValidationUnavailable,
)

TENANT_ID = "1ce6a90f-99c9-4afe-af70-a88ea8b01bd6"
API_CLIENT_ID = "bd3f09d3-d84a-4b29-8555-61a9250cb460"
FRONTEND_CLIENT_ID = "8fe01c76-71af-4761-a51f-21931292f8fa"


class FakeValidator:
    def __init__(self, outcome=None):
        self.outcome = outcome
        self.tokens = []

    def validate(self, token):
        self.tokens.append(token)

        if isinstance(self.outcome, Exception):
            raise self.outcome

        return self.outcome or UserPrincipal(
            user_id=(f"{TENANT_ID}:00000000-0000-0000-0000-000000000001")
        )


@pytest.fixture
def client():
    previous_settings = app.state.settings

    previous_validator = getattr(
        app.state,
        "entra_token_validator",
        None,
    )

    had_validator = hasattr(
        app.state,
        "entra_token_validator",
    )

    app.state.settings = previous_settings.model_copy(
        update={
            "entra_tenant_id": TENANT_ID,
            "entra_api_client_id": API_CLIENT_ID,
            "entra_frontend_client_id": FRONTEND_CLIENT_ID,
        }
    )

    if had_validator:
        delattr(app.state, "entra_token_validator")

    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        app.state.settings = previous_settings

        if had_validator:
            app.state.entra_token_validator = previous_validator
        elif hasattr(app.state, "entra_token_validator"):
            delattr(app.state, "entra_token_validator")


def test_protected_route_rejects_missing_bearer_token(client):
    response = client.get("/retrieval/search")

    assert response.status_code == 401
    assert response.json()["error"] == "authentication_required"
    assert response.headers["WWW-Authenticate"] == "Bearer"
    assert response.headers.get("X-Request-ID")


@pytest.mark.parametrize(
    "authorization",
    [
        "Basic abc123",
        "Bearer",
        "Bearer token with spaces",
        "Bearer ",
    ],
)
def test_protected_route_rejects_malformed_authorization(
    client,
    authorization,
):
    response = client.get(
        "/retrieval/search",
        headers={"Authorization": authorization},
    )

    assert response.status_code == 401
    assert response.json()["error"] == "authentication_required"


def test_protected_route_rejects_invalid_token(client):
    app.state.entra_token_validator = FakeValidator(
        EntraAuthenticationError("Invalid access token.")
    )

    response = client.get(
        "/retrieval/search",
        headers={"Authorization": "Bearer invalid-token"},
    )

    assert response.status_code == 401
    assert response.json()["error"] == "invalid_access_token"


def test_temporary_validation_failure_returns_service_unavailable(client):
    app.state.entra_token_validator = FakeValidator(EntraValidationUnavailable("Temporary outage."))

    response = client.get(
        "/retrieval/search",
        headers={"Authorization": "Bearer test-token"},
    )

    assert response.status_code == 503
    assert response.json()["error"] == "authentication_unavailable"


def test_valid_token_reaches_protected_route(client):
    validator = FakeValidator()
    app.state.entra_token_validator = validator

    response = client.get(
        "/retrieval/search",
        headers={"Authorization": "Bearer test-token"},
    )

    # The endpoint expects POST. A 405 means authentication succeeded.
    assert response.status_code == 405
    assert validator.tokens == ["test-token"]


def test_public_health_route_does_not_require_authentication(client):
    response = client.get("/health")

    assert response.status_code == 200


def test_authentication_fails_closed_when_not_configured(client):
    app.state.settings = app.state.settings.model_copy(
        update={
            "entra_tenant_id": None,
            "entra_api_client_id": None,
            "entra_frontend_client_id": None,
        }
    )

    response = client.get(
        "/retrieval/search",
        headers={"Authorization": "Bearer test-token"},
    )

    assert response.status_code == 503
    assert response.json()["error"] == "authentication_unavailable"
