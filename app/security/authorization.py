"""Fail-closed document authorization policy evaluator."""

import json
from dataclasses import dataclass


@dataclass(frozen=True)
class UserPrincipal:
    """Authenticated identity supplied by a trusted authentication layer."""

    user_id: str
    roles: tuple[str, ...] = ()
    is_authenticated: bool = True


@dataclass(frozen=True)
class AuthorizationDecision:
    """Result of a document authorization check."""

    allowed: bool
    reason: str


def _normalized_roles(value: object) -> tuple[str, ...] | None:
    """Parse and validate a collection of role names."""

    if not isinstance(value, str):
        return None

    try:
        roles = json.loads(value)
    except (json.JSONDecodeError, TypeError):
        return None

    if not isinstance(roles, list):
        return None

    if any(not isinstance(role, str) or not role.strip() for role in roles):
        return None

    return tuple(dict.fromkeys(role.strip().lower() for role in roles))


def _principal_roles(value: object) -> tuple[str, ...] | None:
    """Validate roles supplied by the authenticated principal."""

    if not isinstance(value, (tuple, list)):
        return None

    if any(not isinstance(role, str) or not role.strip() for role in value):
        return None

    return tuple(dict.fromkeys(role.strip().lower() for role in value))


def authorize_document(
    metadata: dict,
    principal: UserPrincipal,
) -> AuthorizationDecision:
    """
    Evaluate whether an authenticated principal can access a document.

    PUBLIC documents require an explicitly configured policy.
    Other classifications require document ownership or an explicit role match.
    Department membership alone never grants access.

    This function evaluates policy only. It does not authenticate users.
    """

    denied = AuthorizationDecision(
        allowed=False,
        reason="access_denied",
    )

    if not isinstance(principal, UserPrincipal):
        return AuthorizationDecision(False, "invalid_principal")

    if principal.is_authenticated is not True:
        return AuthorizationDecision(False, "authentication_required")

    if not isinstance(principal.user_id, str) or not principal.user_id.strip():
        return AuthorizationDecision(False, "invalid_identity")

    principal_roles = _principal_roles(principal.roles)

    if principal_roles is None:
        return AuthorizationDecision(False, "invalid_principal_roles")

    if not isinstance(metadata, dict):
        return AuthorizationDecision(False, "invalid_document_metadata")

    if metadata.get("access_policy_configured") is not True:
        return AuthorizationDecision(False, "policy_not_configured")

    classification = metadata.get("classification")

    if not isinstance(classification, str) or classification not in {
        "public",
        "internal",
        "confidential",
        "restricted",
    }:
        return AuthorizationDecision(False, "invalid_classification")

    document_owner = metadata.get("owner_id")

    if not isinstance(document_owner, str):
        return AuthorizationDecision(False, "invalid_document_metadata")

    allowed_roles = _normalized_roles(metadata.get("allowed_roles"))

    if allowed_roles is None:
        return AuthorizationDecision(False, "invalid_document_policy")

    if classification == "public":
        return AuthorizationDecision(True, "public_policy")

    if document_owner.strip() and document_owner.strip() == principal.user_id.strip():
        return AuthorizationDecision(True, "document_owner")

    if set(principal_roles).intersection(allowed_roles):
        return AuthorizationDecision(True, "permitted_role")

    return denied
