from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.schemas.extraction import ExtractionField
from app.security.authorization import UserPrincipal
from app.workflows.extraction_workflow import execute_extraction_workflow

OPERATING_HOURS = (
    "The fictional Knowledge Operations desk is available Monday through "
    "Friday, from 9:00 AM to 5:30 PM India Standard Time. "
    "The desk is closed on Saturdays, Sundays, and published company holidays."
)


@pytest.fixture
def principal():
    return UserPrincipal(
        user_id="extraction-test-user",
        roles=("knowledge-reader",),
    )


@pytest.fixture
def fields():
    return [
        ExtractionField(
            name="Opening time",
            value_type="time",
            aliases=["opening time"],
        )
    ]


def make_chunk(content):
    return SimpleNamespace(
        content=content,
        metadata={
            "document_id": "document-1",
            "source": "operations.pdf",
            "file_type": "pdf",
            "chunk_id": "chunk-1",
            "page_number": 1,
        },
        relevance_score=0.82,
    )


def test_extraction_workflow_returns_structured_results(principal, fields):
    retrieval = Mock()
    retrieval.search.return_value = [make_chunk(OPERATING_HOURS)]

    result = execute_extraction_workflow(
        "Find opening time",
        fields,
        principal,
        retrieval,
        5,
    )

    assert result["status"] == "complete"
    assert result["fields_found"] == 1
    assert result["fields"][0]["value"] == "9:00 AM"
    assert result["fields"][0]["status"] == "found"
    assert result["query"] == "Find opening time"
    assert result["results_count"] == 1
    assert result["fields"][0]["evidence"]

    retrieval.search.assert_called_once_with(
        "Opening time",
        principal,
        5,
    )


def test_extraction_workflow_rejects_empty_query(principal, fields):
    retrieval = Mock()

    with pytest.raises(ValueError, match="query must not be empty"):
        execute_extraction_workflow("   ", fields, principal, retrieval)

    retrieval.search.assert_not_called()


def test_extraction_workflow_requires_authenticated_principal(fields):
    retrieval = Mock()

    with pytest.raises(ValueError, match="authenticated principal"):
        execute_extraction_workflow(
            "Find opening time", fields, None, retrieval
        )

    retrieval.search.assert_not_called()


def test_extraction_workflow_rejects_empty_fields(principal):
    retrieval = Mock()

    with pytest.raises(ValueError, match="At least one extraction field"):
        execute_extraction_workflow(
            "Find opening time", [], principal, retrieval
        )

    retrieval.search.assert_not_called()


def test_extraction_workflow_rejects_invalid_top_k(principal, fields):
    retrieval = Mock()

    with pytest.raises(ValueError, match="top_k must be between 1 and 20"):
        execute_extraction_workflow(
            "Find opening time", fields, principal, retrieval, 21
        )

    retrieval.search.assert_not_called()


def test_extraction_workflow_propagates_retrieval_failure(principal, fields):
    retrieval = Mock()
    retrieval.search.side_effect = RuntimeError("Simulated retrieval failure")

    with pytest.raises(RuntimeError, match="Simulated retrieval failure"):
        execute_extraction_workflow(
            "Find opening time", fields, principal, retrieval
        )


def test_consecutive_extraction_workflows_keep_users_isolated(fields):
    first_principal = UserPrincipal(
        user_id="extraction-user-one",
        roles=("knowledge-reader",),
    )
    second_principal = UserPrincipal(
        user_id="extraction-user-two",
        roles=("knowledge-reader",),
    )

    first_retrieval = Mock()
    first_retrieval.search.return_value = []
    second_retrieval = Mock()
    second_retrieval.search.return_value = []

    first_result = execute_extraction_workflow(
        "First user's query", fields, first_principal, first_retrieval
    )
    second_result = execute_extraction_workflow(
        "Second user's query", fields, second_principal, second_retrieval
    )

    assert first_result["query"] == "First user's query"
    assert second_result["query"] == "Second user's query"

    first_retrieval.search.assert_called_once_with(
        "Opening time", first_principal, 5
    )
    second_retrieval.search.assert_called_once_with(
        "Opening time", second_principal, 5
    )

