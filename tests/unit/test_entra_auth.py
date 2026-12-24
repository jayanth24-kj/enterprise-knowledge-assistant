"""Unit tests for Microsoft Entra access-token validation."""

import time
from types import SimpleNamespace
from uuid import uuid4

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa

from app.core.config import Settings
from app.security.authorization import UserPrincipal
from app.security.entra import (
    EntraAuthenticationError,
    EntraTokenValidator,
)

TENANT_ID = str(uuid4())
API_CLIENT_ID = str(uuid4())
FRONTEND_CLIENT_ID = str(uuid4())
OBJECT_ID = str(uuid4())

ISSUER = f"https://login.microsoftonline.com/{TENANT_ID}/v2.0"


@pytest.fixture
def signing_keys():
    """Create an ephemeral RSA key pair for local token tests."""
    private_key = rsa.generate_private_key(
        public_exponent=65537,
        key_size=2048,
    )
    return private_key, private_key.public_key()


@pytest.fixture
def validator(signing_keys):
    """Build a validator with a local, network-free JWKS substitute."""
    _, public_key = signing_keys

    class FakeJwksClient:
        def get_signing_key_from_jwt(self, token):
            return SimpleNamespace(key=public_key)

    settings = Settings(
        _env_file=None,
        entra_tenant_id=TENANT_ID,
        entra_api_client_id=API_CLIENT_ID,
        entra_frontend_client_id=FRONTEND_CLIENT_ID,
    )

    return EntraTokenValidator(
        settings=settings,
        jwks_client=FakeJwksClient(),
    )


def make_claims(**overrides):
    """Build a valid baseline v2 delegated access-token claim set."""
    now = int(time.time())

    claims = {
        "iss": ISSUER,
        "aud": API_CLIENT_ID,
        "tid": TENANT_ID,
        "oid": OBJECT_ID,
        "ver": "2.0",
        "azp": FRONTEND_CLIENT_ID,
        "scp": "access_as_user",
        "iat": now,
        "nbf": now - 5,
        "exp": now + 300,
    }
    claims.update(overrides)
    return claims


def make_token(signing_keys, claims=None, algorithm="RS256"):
    """Sign a test token using the ephemeral RSA private key."""
    private_key, _ = signing_keys
    signing_key = (
        private_key if algorithm == "RS256" else b"test-only-hmac-secret-for-invalid-algorithm-test"
    )

    return jwt.encode(
        claims or make_claims(),
        signing_key,
        algorithm=algorithm,
        headers={"kid": "local-test-key"},
    )


def test_valid_token_returns_tenant_scoped_principal(
    validator,
    signing_keys,
):
    token = make_token(signing_keys)

    principal = validator.validate(token)

    assert isinstance(principal, UserPrincipal)
    assert principal.user_id == f"{TENANT_ID}:{OBJECT_ID}"
    assert principal.roles == ()
    assert principal.is_authenticated is True


@pytest.mark.parametrize(
    "claim_overrides",
    [
        {"iss": "https://login.microsoftonline.com/common/v2.0"},
        {"aud": str(uuid4())},
        {"tid": str(uuid4())},
        {"ver": "1.0"},
        {"azp": str(uuid4())},
        {"scp": "User.Read"},
        {"scp": ""},
        {"oid": "not-a-uuid"},
        {"exp": int(time.time()) - 300},
        {"nbf": int(time.time()) + 300},
        {"iat": int(time.time()) + 300},
    ],
    ids=[
        "wrong-issuer",
        "wrong-audience",
        "wrong-tenant",
        "wrong-token-version",
        "wrong-frontend-client",
        "missing-required-scope",
        "empty-scope",
        "invalid-object-id",
        "expired-token",
        "not-yet-valid",
        "future-issued-token",
    ],
)
def test_invalid_claims_are_rejected(
    validator,
    signing_keys,
    claim_overrides,
):
    token = make_token(
        signing_keys,
        make_claims(**claim_overrides),
    )

    with pytest.raises(EntraAuthenticationError):
        validator.validate(token)


def test_missing_required_claim_is_rejected(
    validator,
    signing_keys,
):
    claims = make_claims()
    del claims["oid"]
    token = make_token(signing_keys, claims)

    with pytest.raises(EntraAuthenticationError):
        validator.validate(token)


def test_wrong_signing_algorithm_is_rejected(
    validator,
    signing_keys,
):
    token = make_token(
        signing_keys,
        algorithm="HS256",
    )

    with pytest.raises(EntraAuthenticationError):
        validator.validate(token)


@pytest.mark.parametrize(
    "token",
    [
        "",
        "not-a-jwt",
        "a" * 16_385,
        None,
        123,
    ],
)
def test_malformed_tokens_are_rejected(validator, token):
    with pytest.raises(EntraAuthenticationError):
        validator.validate(token)


def test_unconfigured_tenant_is_rejected():
    settings = Settings(
        _env_file=None,
        entra_api_client_id=API_CLIENT_ID,
        entra_frontend_client_id=FRONTEND_CLIENT_ID,
    )

    with pytest.raises(EntraAuthenticationError):
        EntraTokenValidator(settings)


def test_invalid_application_identifier_is_rejected():
    settings = Settings(
        _env_file=None,
        entra_tenant_id="not-a-uuid",
        entra_api_client_id=API_CLIENT_ID,
        entra_frontend_client_id=FRONTEND_CLIENT_ID,
    )

    with pytest.raises(EntraAuthenticationError):
        EntraTokenValidator(settings)
