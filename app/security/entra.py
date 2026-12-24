"""Microsoft Entra ID v2 access-token validation."""

import logging
import re
from uuid import UUID

import jwt
from jwt import PyJWKClient
from jwt.exceptions import PyJWTError

from app.core.config import Settings
from app.security.authorization import UserPrincipal

logger = logging.getLogger(__name__)

_MAX_TOKEN_LENGTH = 16_384
_ALLOWED_ALGORITHM = "RS256"


class EntraAuthenticationError(Exception):
    """Raised when Entra configuration or an access token is invalid."""


class EntraValidationUnavailable(EntraAuthenticationError):
    """Raised when token validation cannot complete due to a temporary outage."""


class EntraTokenValidator:
    """Validate single-tenant Microsoft Entra v2 access tokens."""

    def __init__(
        self,
        settings: Settings,
        jwks_client: PyJWKClient | None = None,
    ) -> None:
        self.settings = settings

        if not settings.entra_auth_configured:
            raise EntraAuthenticationError("Microsoft Entra authentication is not configured.")

        try:
            self.tenant_id = str(UUID(settings.entra_tenant_id.strip()))
            self.api_client_id = str(UUID(settings.entra_api_client_id.strip()))
            self.frontend_client_id = str(UUID(settings.entra_frontend_client_id.strip()))
        except (ValueError, AttributeError):
            raise EntraAuthenticationError(
                "Microsoft Entra application identifiers are invalid."
            ) from None

        scope = settings.entra_required_scope.strip()

        if not re.fullmatch(r"[A-Za-z0-9._-]{1,128}", scope):
            raise EntraAuthenticationError(
                "Microsoft Entra delegated scope configuration is invalid."
            )

        self.required_scope = scope
        self.issuer = f"https://login.microsoftonline.com/{self.tenant_id}/v2.0"
        self.jwks_uri = f"https://login.microsoftonline.com/{self.tenant_id}/discovery/v2.0/keys"

        self.jwks_client = jwks_client or PyJWKClient(
            self.jwks_uri,
            cache_keys=True,
            timeout=5,
            lifespan=3600,
        )

    def validate(self, token: str) -> UserPrincipal:
        """Validate a bearer access token and return its trusted principal."""

        if not isinstance(token, str) or not token or len(token) > _MAX_TOKEN_LENGTH:
            raise EntraAuthenticationError("Invalid access token.")

        try:
            header = jwt.get_unverified_header(token)

            if header.get("alg") != _ALLOWED_ALGORITHM:
                raise EntraAuthenticationError("Invalid access token.")

            if not isinstance(header.get("kid"), str) or not header["kid"]:
                raise EntraAuthenticationError("Invalid access token.")

            signing_key = self.jwks_client.get_signing_key_from_jwt(token)

            claims = jwt.decode(
                token,
                signing_key.key,
                algorithms=[_ALLOWED_ALGORITHM],
                audience=self.api_client_id,
                issuer=self.issuer,
                leeway=60,
                options={
                    "require": [
                        "exp",
                        "iat",
                        "nbf",
                        "iss",
                        "aud",
                        "tid",
                        "oid",
                        "ver",
                        "azp",
                        "scp",
                    ],
                    "verify_signature": True,
                    "verify_exp": True,
                    "verify_iat": True,
                    "verify_nbf": True,
                    "verify_iss": True,
                    "verify_aud": True,
                },
            )

            if claims.get("tid") != self.tenant_id:
                raise EntraAuthenticationError("Invalid access token.")

            if claims.get("ver") != "2.0":
                raise EntraAuthenticationError("Invalid access token.")

            if claims.get("azp") != self.frontend_client_id:
                raise EntraAuthenticationError("Invalid access token.")

            scopes = claims.get("scp")

            if not isinstance(scopes, str) or self.required_scope not in scopes.split():
                raise EntraAuthenticationError("Invalid access token.")

            object_id = claims.get("oid")

            if not isinstance(object_id, str):
                raise EntraAuthenticationError("Invalid access token.")

            object_id = str(UUID(object_id))

            return UserPrincipal(
                user_id=f"{self.tenant_id}:{object_id}",
                roles=(),
                is_authenticated=True,
            )

        except EntraAuthenticationError:
            raise
        except (PyJWTError, ValueError, TypeError, KeyError) as exc:
            logger.info(
                "Entra access-token validation rejected | error_type=%s",
                type(exc).__name__,
            )
            raise EntraAuthenticationError("Invalid or expired access token.") from None
        except Exception as exc:
            logger.warning(
                "Entra signing-key retrieval failed | error_type=%s",
                type(exc).__name__,
            )
            raise EntraValidationUnavailable(
                "Access-token validation is temporarily unavailable."
            ) from None
