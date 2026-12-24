from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.schemas.extraction import ExtractionField
from app.security.authorization import UserPrincipal
from app.workflows.document_workflow import execute_document_workflow


@pytest.fixture
def principal():
    return UserPrincipal(
        user_id="unified-workflow-user",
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


def make_chunk():
    return SimpleNamespace(
        content=(
            "The fictional Knowledge Operations desk is available "
            "Monday through Friday, from 9:00 AM to 5:30 PM IST."
        ),
        metadata={
            "document_id": "document-1",
            "source": "operations.pdf",
            "file_type": "pdf",
            "chunk_id": "chunk-1",
            "page_number": 1,
        },
        relevance_score=0.82,
    )


def test_dispatches_extraction_mode(principal, fields):
    retrieval = Mock()
    retrieval.search.return_value = [make_chunk()]

    result = execute_document_workflow(
        "extract",
        "Find opening time",
        principal,
        retrieval,
        fields=fields,
    )

    assert result["status"] == "complete"
    assert result["fields_found"] == 1
    assert result["fields"][0]["value"] == "9:00 AM"
    retrieval.search.assert_called_once_with(
        "Opening time", principal, 5
    )


def test_dispatches_ask_mode(principal):
    retrieval = Mock()
    retrieval.search.return_value = []
    model_factory = Mock()
    answer_generator = Mock()

    result = execute_document_workflow(
        "ask",
        "What are the operating hours?",
        principal,
        retrieval,
        settings=object(),
        model_factory=model_factory,
        answer_generator=answer_generator,
    )

    assert result["status"] == "insufficient_evidence"
    model_factory.assert_not_called()
    answer_generator.assert_not_called()


@pytest.mark.parametrize("mode", ["invalid", "", None])
def test_rejects_invalid_mode(principal, mode):
    with pytest.raises(ValueError, match="mode"):
        execute_document_workflow(mode, "Question", principal, Mock())


def test_rejects_empty_query(principal):
    with pytest.raises(ValueError, match="Query must not be empty"):
        execute_document_workflow("ask", "  ", principal, Mock())


def test_requires_principal():
    with pytest.raises(ValueError, match="authenticated principal"):
        execute_document_workflow("ask", "Question", None, Mock())


@pytest.mark.parametrize("top_k", [0, 21, True, -1])
def test_rejects_invalid_top_k(principal, top_k):
    with pytest.raises(ValueError, match="top_k"):
        execute_document_workflow(
            "ask", "Question", principal, Mock(), top_k=top_k
        )


def test_extraction_requires_fields(principal):
    with pytest.raises(ValueError, match="extraction field"):
        execute_document_workflow(
            "extract", "Find opening time", principal, Mock()
        )


def test_ask_requires_rag_dependencies(principal):
    with pytest.raises(ValueError, match="RAG dependencies"):
        execute_document_workflow("ask", "Question", principal, Mock())


def test_ask_rejects_extraction_fields(principal, fields):
    with pytest.raises(ValueError, match="only valid in extract mode"):
        execute_document_workflow(
            "ask",
            "Question",
            principal,
            Mock(),
            fields=fields,
            settings=object(),
            model_factory=Mock(),
            answer_generator=Mock(),
        )
