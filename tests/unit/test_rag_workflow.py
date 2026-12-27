from unittest.mock import Mock

import pytest

from app.retrieval.chroma_store import RetrievedChunk
from app.security.authorization import UserPrincipal
from app.workflows.rag_workflow import execute_rag_workflow


@pytest.fixture
def principal():
    return UserPrincipal(
        user_id="workflow-test-user",
        roles=("knowledge-reader",),
    )


@pytest.fixture
def chunk():
    return RetrievedChunk(
        content="The Knowledge Operations desk operates Monday to Friday.",
        metadata={
            "document_id": "doc-123",
            "source": "operations.md",
            "file_type": "markdown",
            "chunk_id": "chunk-1",
            "page_number": 1,
        },
        distance=0.2,
        relevance_score=0.8,
    )


def run_workflow(
    query,
    principal,
    chunks,
    model_factory=None,
    answer_generator=None,
    retrieval_error=None,
):
    retrieval = Mock()

    if retrieval_error is not None:
        retrieval.search.side_effect = retrieval_error
    else:
        retrieval.search.return_value = chunks

    settings = object()
    model_factory = model_factory or Mock(return_value=object())
    answer_generator = answer_generator or Mock(
        return_value=("The desk operates Monday to Friday. [S1]", [])
    )

    result = execute_rag_workflow(
        query=query,
        principal=principal,
        top_k=5,
        retrieval_service=retrieval,
        settings=settings,
        model_factory=model_factory,
        answer_generator=answer_generator,
    )

    return result, retrieval, model_factory, answer_generator


def test_workflow_generates_grounded_answer(principal, chunk):
    expected_sources = [
        {
            "source_id": "S1",
            "document_id": "doc-123",
            "source": "operations.md",
            "file_type": "markdown",
            "chunk_id": "chunk-1",
            "page_number": 1,
            "relevance_score": 0.8,
        }
    ]
    model = object()
    model_factory = Mock(return_value=model)
    answer_generator = Mock(
        return_value=("The desk operates Monday to Friday. [S1]", expected_sources)
    )

    result, retrieval, _, _ = run_workflow(
        "  What are the desk working days?  ",
        principal,
        [chunk],
        model_factory,
        answer_generator,
    )

    assert result["status"] == "answered"
    assert result["answer"] == "The desk operates Monday to Friday. [S1]"
    assert result["sources"] == expected_sources
    retrieval.search.assert_called_once_with(
        "What are the desk working days?",
        principal,
        5,
    )
    model_factory.assert_called_once()
    answer_generator.assert_called_once_with(
        "What are the desk working days?",
        [chunk],
        model,
    )


def test_workflow_abstains_when_model_returns_explicit_marker(principal, chunk):
    answer_generator = Mock(return_value=("  [[INSUFFICIENT_EVIDENCE]]  ", [{"source_id": "S1"}]))

    result, _, _, _ = run_workflow(
        "What is the cafeteria allowance?",
        principal,
        [chunk],
        answer_generator=answer_generator,
    )

    assert result["status"] == "insufficient_evidence"
    assert result["sources"] == []
    assert "couldn't find sufficiently relevant information" in result["answer"]


def test_workflow_does_not_misclassify_normal_answer(principal, chunk):
    answer = "The document says there is insufficient information about holidays. [S1]"
    result, _, _, _ = run_workflow(
        "What does the document say about holidays?",
        principal,
        [chunk],
        answer_generator=Mock(return_value=(answer, [{"source_id": "S1"}])),
    )

    assert result["status"] == "answered"
    assert result["answer"] == answer
    assert result["sources"] == [{"source_id": "S1"}]


def test_workflow_abstains_without_authorized_evidence(principal):
    model_factory = Mock()
    answer_generator = Mock()

    result, retrieval, _, _ = run_workflow(
        "What are the confidential company plans?",
        principal,
        [],
        model_factory,
        answer_generator,
    )

    assert result["status"] == "insufficient_evidence"
    assert result["sources"] == []
    assert "couldn't find sufficiently relevant information" in result["answer"]
    retrieval.search.assert_called_once()
    model_factory.assert_not_called()
    answer_generator.assert_not_called()


def test_workflow_rejects_empty_query(principal):
    retrieval = Mock()
    model_factory = Mock()
    answer_generator = Mock()

    with pytest.raises(ValueError, match="Question must not be empty"):
        execute_rag_workflow(
            query="   ",
            principal=principal,
            top_k=5,
            retrieval_service=retrieval,
            settings=object(),
            model_factory=model_factory,
            answer_generator=answer_generator,
        )

    retrieval.search.assert_not_called()
    model_factory.assert_not_called()
    answer_generator.assert_not_called()


def test_workflow_requires_authenticated_principal(chunk):
    retrieval = Mock()

    with pytest.raises(ValueError, match="authenticated principal"):
        execute_rag_workflow(
            query="What does the document say?",
            principal=None,
            top_k=5,
            retrieval_service=retrieval,
            settings=object(),
            model_factory=Mock(),
            answer_generator=Mock(),
        )

    retrieval.search.assert_not_called()


def test_workflow_propagates_retrieval_failure(principal):
    retrieval_error = RuntimeError("Simulated retrieval failure")
    model_factory = Mock()
    answer_generator = Mock()

    with pytest.raises(RuntimeError, match="Simulated retrieval failure"):
        run_workflow(
            "What does the document say?",
            principal,
            [],
            model_factory,
            answer_generator,
            retrieval_error,
        )

    model_factory.assert_not_called()
    answer_generator.assert_not_called()


def test_consecutive_workflows_keep_user_state_isolated(chunk):
    first_principal = UserPrincipal(
        user_id="user-one",
        roles=("knowledge-reader",),
    )
    second_principal = UserPrincipal(
        user_id="user-two",
        roles=("knowledge-reader",),
    )

    first_retrieval = Mock()
    first_retrieval.search.return_value = [chunk]

    second_retrieval = Mock()
    second_retrieval.search.return_value = []

    first_generator = Mock(return_value=("First user's answer. [S1]", [{"source_id": "S1"}]))
    second_generator = Mock()

    first_result = execute_rag_workflow(
        "Question one",
        first_principal,
        5,
        first_retrieval,
        object(),
        Mock(return_value=object()),
        first_generator,
    )

    second_result = execute_rag_workflow(
        "Question two",
        second_principal,
        5,
        second_retrieval,
        object(),
        Mock(return_value=object()),
        second_generator,
    )

    assert first_result["status"] == "answered"
    assert first_result["answer"] == "First user's answer. [S1]"
    assert second_result["status"] == "insufficient_evidence"
    assert second_result["sources"] == []

    first_retrieval.search.assert_called_once_with(
        "Question one",
        first_principal,
        5,
    )
    second_retrieval.search.assert_called_once_with(
        "Question two",
        second_principal,
        5,
    )
    second_generator.assert_not_called()
