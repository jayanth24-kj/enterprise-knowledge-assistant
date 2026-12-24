"""Tests for fail-closed document authorization."""

import json

import pytest

from app.security.authorization import UserPrincipal, authorize_document


def make_metadata(**overrides):
    metadata = {
        "classification": "internal",
        "owner_id": "document-owner",
        "department": "Finance",
        "allowed_roles": json.dumps(["finance_analyst"]),
        "access_policy_configured": True,
    }
    metadata.update(overrides)
    return metadata


def make_principal(**overrides):
    values = {
        "user_id": "employee-100",
        "roles": (),
        "is_authenticated": True,
    }
    values.update(overrides)
    return UserPrincipal(**values)


def test_document_owner_is_allowed():
    result = authorize_document(
        make_metadata(),
        make_principal(user_id="document-owner"),
    )

    assert result.allowed is True
    assert result.reason == "document_owner"


def test_matching_role_is_allowed():
    result = authorize_document(
        make_metadata(),
        make_principal(roles=("finance_analyst",)),
    )

    assert result.allowed is True
    assert result.reason == "permitted_role"


def test_role_matching_is_case_insensitive():
    result = authorize_document(
        make_metadata(allowed_roles='["Finance_Manager"]'),
        make_principal(roles=(" FINANCE_MANAGER ",)),
    )

    assert result.allowed is True


def test_explicit_public_policy_allows_authenticated_user():
    result = authorize_document(
        make_metadata(
            classification="public",
            owner_id="",
            allowed_roles="[]",
        ),
        make_principal(),
    )

    assert result.allowed is True
    assert result.reason == "public_policy"


@pytest.mark.parametrize(
    "classification",
    ["internal", "confidential", "restricted"],
)
def test_non_public_documents_require_owner_or_permitted_role(classification):
    result = authorize_document(
        make_metadata(classification=classification, owner_id="someone-else"),
        make_principal(),
    )

    assert result.allowed is False
    assert result.reason == "access_denied"


def test_department_match_alone_does_not_grant_access():
    result = authorize_document(
        make_metadata(owner_id="someone-else", allowed_roles="[]"),
        make_principal(),
    )

    assert result.allowed is False


def test_unauthenticated_principal_is_denied_even_for_public_document():
    result = authorize_document(
        make_metadata(
            classification="public",
            owner_id="",
            allowed_roles="[]",
        ),
        make_principal(is_authenticated=False),
    )

    assert result.allowed is False
    assert result.reason == "authentication_required"


def test_missing_identity_is_denied():
    result = authorize_document(
        make_metadata(),
        make_principal(user_id=" "),
    )

    assert result.allowed is False
    assert result.reason == "invalid_identity"


def test_missing_policy_is_denied():
    result = authorize_document(
        make_metadata(access_policy_configured=False),
        make_principal(user_id="document-owner"),
    )

    assert result.allowed is False
    assert result.reason == "policy_not_configured"


def test_missing_policy_field_is_denied():
    metadata = make_metadata()
    del metadata["access_policy_configured"]

    result = authorize_document(metadata, make_principal())

    assert result.allowed is False
    assert result.reason == "policy_not_configured"


def test_invalid_classification_is_denied():
    result = authorize_document(
        make_metadata(classification="top-secret"),
        make_principal(user_id="document-owner"),
    )

    assert result.allowed is False
    assert result.reason == "invalid_classification"


@pytest.mark.parametrize(
    "classification",
    [None, ["internal"], {"value": "internal"}, 123],
)
def test_non_string_classification_is_denied(classification):
    result = authorize_document(
        make_metadata(classification=classification),
        make_principal(user_id="document-owner"),
    )

    assert result.allowed is False
    assert result.reason == "invalid_classification"


@pytest.mark.parametrize(
    "roles",
    [
        "not-json",
        "{}",
        '"finance_analyst"',
        '["finance_analyst", 123]',
        '[""]',
    ],
)
def test_malformed_document_roles_are_denied(roles):
    result = authorize_document(
        make_metadata(allowed_roles=roles),
        make_principal(user_id="document-owner"),
    )

    assert result.allowed is False
    assert result.reason == "invalid_document_policy"


def test_missing_document_owner_field_is_denied():
    metadata = make_metadata()
    del metadata["owner_id"]

    result = authorize_document(metadata, make_principal())

    assert result.allowed is False
    assert result.reason == "invalid_document_metadata"


def test_invalid_document_owner_type_is_denied():
    result = authorize_document(
        make_metadata(owner_id=None),
        make_principal(),
    )

    assert result.allowed is False
    assert result.reason == "invalid_document_metadata"


def test_invalid_principal_type_is_denied():
    result = authorize_document(make_metadata(), object())

    assert result.allowed is False
    assert result.reason == "invalid_principal"


def test_invalid_principal_roles_are_denied():
    result = authorize_document(
        make_metadata(),
        make_principal(roles=("finance_analyst", 123)),
    )

    assert result.allowed is False
    assert result.reason == "invalid_principal_roles"


def test_empty_document_roles_do_not_grant_access():
    result = authorize_document(
        make_metadata(allowed_roles="[]", owner_id="someone-else"),
        make_principal(roles=("finance_analyst",)),
    )

    assert result.allowed is False


def test_duplicate_roles_do_not_change_authorization():
    result = authorize_document(
        make_metadata(allowed_roles='["finance_analyst","finance_analyst"]'),
        make_principal(roles=("finance_analyst", "FINANCE_ANALYST")),
    )

    assert result.allowed is True


def test_confidential_owner_can_access_without_role():
    result = authorize_document(
        make_metadata(
            classification="confidential",
            owner_id="employee-100",
            allowed_roles="[]",
        ),
        make_principal(user_id="employee-100"),
    )

    assert result.allowed is True
    assert result.reason == "document_owner"


def test_restricted_document_requires_explicit_role_or_owner():
    result = authorize_document(
        make_metadata(
            classification="restricted",
            owner_id="another-owner",
            allowed_roles='["security_admin"]',
        ),
        make_principal(roles=("finance_analyst",)),
    )

    assert result.allowed is False
