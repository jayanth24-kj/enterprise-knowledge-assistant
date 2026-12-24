import json

import pytest

from app.ingestion.loader import load_document
from app.ingestion.security import (
    DocumentClassification,
    DocumentSecurityMetadata,
)


def test_default_policy_is_internal_and_denies_role_access(tmp_path):
    path = tmp_path / "internal.txt"
    path.write_text("Internal company information.", encoding="utf-8")

    document = load_document(path)[0]

    metadata = document.metadata

    assert metadata["classification"] == "internal"
    assert metadata["allowed_roles"] == "[]"
    assert metadata["access_policy_configured"] is False
    assert metadata["owner_id"] == ""
    assert metadata["department"] == ""


@pytest.mark.parametrize(
    "classification",
    [
        DocumentClassification.PUBLIC,
        DocumentClassification.INTERNAL,
        DocumentClassification.CONFIDENTIAL,
        DocumentClassification.RESTRICTED,
    ],
)
def test_all_classification_levels_are_supported(classification):
    policy = DocumentSecurityMetadata(classification=classification)

    assert policy.to_metadata()["classification"] == classification.value


def test_explicit_security_policy_is_attached_to_document(tmp_path):
    path = tmp_path / "finance.txt"
    path.write_text("Financial information.", encoding="utf-8")

    policy = DocumentSecurityMetadata(
        classification=DocumentClassification.CONFIDENTIAL,
        owner_id="employee-123",
        department="Finance",
        allowed_roles=("finance_analyst", "finance_manager"),
    )

    document = load_document(path, security_metadata=policy)[0]

    assert document.metadata["classification"] == "confidential"
    assert document.metadata["owner_id"] == "employee-123"
    assert document.metadata["department"] == "Finance"
    assert json.loads(document.metadata["allowed_roles"]) == [
        "finance_analyst",
        "finance_manager",
    ]
    assert document.metadata["access_policy_configured"] is True


def test_roles_are_normalized_and_deduplicated():
    policy = DocumentSecurityMetadata(
        allowed_roles=(" Finance_Analyst ", "finance_analyst", "HR_Manager"),
    )

    assert policy.allowed_roles == ("finance_analyst", "hr_manager")


def test_invalid_classification_is_rejected():
    with pytest.raises(ValueError, match="classification"):
        DocumentSecurityMetadata(classification="top-secret")


def test_invalid_roles_are_rejected():
    with pytest.raises(ValueError, match="non-empty"):
        DocumentSecurityMetadata(allowed_roles=("finance", ""))


def test_roles_string_is_rejected():
    with pytest.raises(ValueError, match="collection"):
        DocumentSecurityMetadata(allowed_roles="finance")


def test_security_metadata_is_immutable():
    policy = DocumentSecurityMetadata(
        classification=DocumentClassification.RESTRICTED,
        allowed_roles=("security_admin",),
    )

    with pytest.raises(AttributeError):
        policy.owner_id = "someone-else"


def test_explicit_public_policy_is_distinguishable_from_default(tmp_path):
    path = tmp_path / "announcement.txt"
    path.write_text("Public announcement.", encoding="utf-8")

    policy = DocumentSecurityMetadata(
        classification=DocumentClassification.PUBLIC,
    )

    document = load_document(path, security_metadata=policy)[0]

    assert document.metadata["classification"] == "public"
    assert document.metadata["access_policy_configured"] is True


def test_security_metadata_is_chroma_scalar_compatible():
    policy = DocumentSecurityMetadata(
        classification=DocumentClassification.RESTRICTED,
        owner_id="owner-1",
        department="Legal",
        allowed_roles=("legal_admin",),
    )

    metadata = policy.to_metadata()

    assert all(isinstance(value, (str, int, float, bool)) for value in metadata.values())
    assert json.loads(metadata["allowed_roles"]) == ["legal_admin"]


def test_policy_metadata_is_preserved_across_pdf_pages(
    tmp_path,
    monkeypatch,
):
    import app.ingestion.loader as loader_module

    path = tmp_path / "policy.pdf"
    path.write_bytes(b"%PDF-test-content")

    class FakePage:
        def __init__(self, content):
            self.content = content

        def extract_text(self):
            return self.content

    class FakeReader:
        is_encrypted = False

        def __init__(self, stream, strict=True):
            self.pages = [
                FakePage("First page"),
                FakePage("Second page"),
            ]

    monkeypatch.setattr(loader_module, "PdfReader", FakeReader)

    policy = DocumentSecurityMetadata(
        classification=DocumentClassification.RESTRICTED,
        owner_id="legal-owner",
        department="Legal",
        allowed_roles=("legal_admin",),
    )

    documents = load_document(
        path,
        security_metadata=policy,
    )

    assert len(documents) == 2

    for document in documents:
        assert document.metadata["classification"] == "restricted"
        assert document.metadata["owner_id"] == "legal-owner"
        assert document.metadata["department"] == "Legal"
        assert document.metadata["allowed_roles"] == '["legal_admin"]'
        assert document.metadata["access_policy_configured"] is True
