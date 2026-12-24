"""Security and authorization components."""

from app.security.authorization import (
    AuthorizationDecision,
    UserPrincipal,
    authorize_document,
)

__all__ = [
    "AuthorizationDecision",
    "UserPrincipal",
    "authorize_document",
]
