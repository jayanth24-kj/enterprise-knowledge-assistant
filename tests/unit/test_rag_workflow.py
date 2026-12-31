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


def test_exhaustive_query_expands_authorized_neighbors(principal, chunk):
    retrieval = Mock()
    expanded_chunk = RetrievedChunk(
        content="b. Continued requirement item.",
        metadata=dict(chunk.metadata, chunk_id="chunk-2", chunk_index=1),
        distance=1.0,
        relevance_score=0.0,
        cosine_similarity=None,
        score_type="context_continuation",
    )
    retrieval.search.return_value = [chunk]
    retrieval.expand_authorized_neighbors.return_value = [chunk, expanded_chunk]

    answer_generator = Mock(return_value=("a. First. b. Second. [S1] [S2]", [{"source_id": "S1"}]))
    query = "List every requirement from POL-1, in order. Do not omit any requirement."
    result = execute_rag_workflow(
        query,
        principal,
        5,
        retrieval,
        object(),
        Mock(return_value=object()),
        answer_generator,
    )

    assert result["status"] == "answered"
    retrieval.expand_authorized_neighbors.assert_called_once_with(query, [chunk], principal)
    assert len(answer_generator.call_args[0][1]) == 2


def test_ordinary_and_unanswerable_queries_skip_neighbor_expansion(principal, chunk):
    retrieval = Mock()
    retrieval.search.return_value = [chunk]
    execute_rag_workflow(
        "What is the retention period?",
        principal,
        5,
        retrieval,
        object(),
        Mock(return_value=object()),
        Mock(return_value=("7 years [S1]", [{"source_id": "S1"}])),
    )
    retrieval.expand_authorized_neighbors.assert_not_called()

    empty_retrieval = Mock()
    empty_retrieval.search.return_value = []
    result = execute_rag_workflow(
        "List every requirement from UNKNOWN-99, in order.",
        principal,
        5,
        empty_retrieval,
        object(),
        Mock(),
        Mock(),
    )
    assert result["status"] == "insufficient_evidence"
    empty_retrieval.expand_authorized_neighbors.assert_not_called()


def test_generate_grounded_answer_exposes_score_type_and_cosine_similarity():
    from app.services.rag_service import generate_grounded_answer

    ch = RetrievedChunk(
        content="Retention is 7 years.",
        metadata={
            "document_id": "doc-1",
            "source": "policy.pdf",
            "file_type": "pdf",
            "chunk_id": "chunk-1",
            "page_number": 7,
        },
        distance=0.55,
        relevance_score=-1.25,
        cosine_similarity=0.45,
        score_type="reranker_logit",
    )
    model = Mock()
    model.invoke.return_value = Mock(content="7 years [S1]")
    _answer, sources = generate_grounded_answer("Retention?", [ch], model)

    assert sources[0]["relevance_score"] == -1.25
    assert sources[0]["cosine_similarity"] == 0.45
    assert sources[0]["score_type"] == "reranker_logit"


def test_scoped_compact_document_answers_meta_query_and_abstains_unsupported(principal):
    from app.services.rag_service import INSUFFICIENT_EVIDENCE_MARKER

    doc_chunk = RetrievedChunk(
        content="Candidate Profile: Alex Rivera. B.Tech CS. 3 years AI/ML experience.",
        metadata={
            "document_id": "doc-resume",
            "source": "Alex_Resume.pdf",
            "file_type": "pdf",
            "chunk_id": "r-0",
            "page_number": 1,
            "chunk_index": 0,
        },
        distance=1.0,
        relevance_score=0.0,
        cosine_similarity=None,
        score_type="document_scope",
    )
    retrieval = Mock()
    retrieval.search.return_value = []
    retrieval.get_authorized_document_chunks.return_value = [doc_chunk]

    # Answerable meta-question succeeds via compact scoped chunks.
    answered = execute_rag_workflow(
        "What is the name of the candidate in the uploaded resume?",
        principal,
        5,
        retrieval,
        object(),
        Mock(return_value=object()),
        Mock(return_value=("Alex Rivera [S1]", [{"source_id": "S1", "page_number": 1}])),
        document_id="doc-resume",
    )
    assert answered["status"] == "answered"
    assert answered["answer"] == "Alex Rivera [S1]"
    retrieval.search.assert_called_with(
        "What is the name of the candidate in the uploaded resume?",
        principal,
        5,
        document_id="doc-resume",
    )
    retrieval.get_authorized_document_chunks.assert_called_once_with("doc-resume", principal)

    # Unsupported question against the same selected document abstains cleanly.
    abstained = execute_rag_workflow(
        "What is the cafeteria menu?",
        principal,
        5,
        retrieval,
        object(),
        Mock(return_value=object()),
        Mock(return_value=(INSUFFICIENT_EVIDENCE_MARKER, [])),
        document_id="doc-resume",
    )
    assert abstained["status"] == "insufficient_evidence"
    assert abstained["sources"] == []

    # Without document_id, empty search abstains without calling document-scope fallback.
    global_retrieval = Mock()
    global_retrieval.search.return_value = []
    global_abstained = execute_rag_workflow(
        "What is the name of the candidate?",
        principal,
        5,
        global_retrieval,
        object(),
        Mock(),
        Mock(),
    )
    assert global_abstained["status"] == "insufficient_evidence"
    global_retrieval.get_authorized_document_chunks.assert_not_called()
