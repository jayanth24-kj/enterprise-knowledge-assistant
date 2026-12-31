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


def test_scoped_compact_document_broad_query_expands_despite_single_weak_hit(principal):
    edu_chunk = RetrievedChunk(
        content="EDUCATION: B.Tech Computer Science, 2025.",
        metadata={
            "document_id": "doc-resume",
            "source": "Candidate_Resume.pdf",
            "file_type": "pdf",
            "chunk_id": "r-5",
            "page_number": 1,
            "chunk_index": 5,
        },
        distance=0.6,
        relevance_score=-4.6,
        cosine_similarity=0.4,
        score_type="reranker_logit",
    )
    exp_chunk = RetrievedChunk(
        content="EXPERIENCE: Software Engineering Intern, 2024.",
        metadata={
            "document_id": "doc-resume",
            "source": "Candidate_Resume.pdf",
            "file_type": "pdf",
            "chunk_id": "r-2",
            "page_number": 1,
            "chunk_index": 2,
        },
        distance=1.0,
        relevance_score=0.0,
        cosine_similarity=None,
        score_type="document_scope",
    )
    retrieval = Mock()
    retrieval.search.return_value = [edu_chunk]
    retrieval.get_authorized_document_chunks.return_value = [exp_chunk, edu_chunk]
    answer_generator = Mock(
        return_value=(
            "Education: B.Tech CS [S2]. Experience: Software Engineering Intern [S1].",
            [{"source_id": "S1"}, {"source_id": "S2"}],
        )
    )

    result = execute_rag_workflow(
        "List the educational qualifications and work experience in this resume.",
        principal,
        5,
        retrieval,
        object(),
        Mock(return_value=object()),
        answer_generator,
        document_id="doc-resume",
    )

    assert result["status"] == "answered"
    retrieval.get_authorized_document_chunks.assert_called_once_with("doc-resume", principal)
    passed_chunks = answer_generator.call_args[0][1]
    assert len(passed_chunks) == 2
    assert any("EXPERIENCE" in c.content for c in passed_chunks)
    assert any("EDUCATION" in c.content for c in passed_chunks)


def test_scoped_compact_document_targeted_query_keeps_focused_hits(principal):
    skills_chunk = RetrievedChunk(
        content="SKILLS: Python, FastAPI, LangGraph, ChromaDB.",
        metadata={
            "document_id": "doc-resume",
            "source": "Candidate_Resume.pdf",
            "file_type": "pdf",
            "chunk_id": "r-1",
            "page_number": 1,
            "chunk_index": 1,
        },
        distance=0.35,
        relevance_score=1.3,
        cosine_similarity=0.65,
        score_type="reranker_logit",
    )
    retrieval = Mock()
    retrieval.search.return_value = [skills_chunk]
    answer_generator = Mock(return_value=("Python, FastAPI, LangGraph [S1]", []))

    result = execute_rag_workflow(
        "What technical skills are listed in the uploaded resume?",
        principal,
        5,
        retrieval,
        object(),
        Mock(return_value=object()),
        answer_generator,
        document_id="doc-resume",
    )

    assert result["status"] == "answered"
    retrieval.get_authorized_document_chunks.assert_not_called()
    assert answer_generator.call_args[0][1] == [skills_chunk]


def test_scoped_long_document_preserves_hits_when_compact_fallback_returns_empty(principal):
    hit = RetrievedChunk(
        content="Policy retention is 7 years.",
        metadata={
            "document_id": "doc-long",
            "source": "handbook.pdf",
            "file_type": "pdf",
            "chunk_id": "h-7",
            "page_number": 7,
            "chunk_index": 0,
        },
        distance=0.4,
        relevance_score=2.1,
        cosine_similarity=0.6,
        score_type="reranker_logit",
    )
    retrieval = Mock()
    retrieval.search.return_value = [hit]
    retrieval.get_authorized_document_chunks.return_value = []
    answer_generator = Mock(return_value=("Retention is 7 years [S1].", []))

    result = execute_rag_workflow(
        "Summarize the retention policy and recovery rules.",
        principal,
        5,
        retrieval,
        object(),
        Mock(return_value=object()),
        answer_generator,
        document_id="doc-long",
    )

    assert result["status"] == "answered"
    retrieval.get_authorized_document_chunks.assert_called_once_with("doc-long", principal)
    assert answer_generator.call_args[0][1] == [hit]


def test_scoped_compact_document_preserves_authorization_error(principal):
    from app.retrieval.chroma_store import DocumentAccessDeniedError

    retrieval = Mock()
    retrieval.search.return_value = []
    retrieval.get_authorized_document_chunks.side_effect = DocumentAccessDeniedError("Forbidden")

    with pytest.raises(DocumentAccessDeniedError):
        execute_rag_workflow(
            "Summarize this document.",
            principal,
            5,
            retrieval,
            object(),
            Mock(),
            Mock(),
            document_id="doc-secret",
        )


def test_scoped_compact_document_broad_unanswerable_still_abstains(principal):
    from app.services.rag_service import INSUFFICIENT_EVIDENCE_MARKER

    doc_chunk = RetrievedChunk(
        content="EDUCATION: B.Tech CS. EXPERIENCE: Intern.",
        metadata={
            "document_id": "doc-resume",
            "source": "Candidate_Resume.pdf",
            "file_type": "pdf",
            "chunk_id": "r-0",
            "page_number": 1,
            "chunk_index": 0,
        },
        distance=0.6,
        relevance_score=-4.5,
        cosine_similarity=0.4,
        score_type="reranker_logit",
    )
    retrieval = Mock()
    retrieval.search.return_value = [doc_chunk]
    retrieval.get_authorized_document_chunks.return_value = [doc_chunk]

    result = execute_rag_workflow(
        "List the expected annual salary and notice period.",
        principal,
        5,
        retrieval,
        object(),
        Mock(return_value=object()),
        Mock(return_value=(INSUFFICIENT_EVIDENCE_MARKER, [])),
        document_id="doc-resume",
    )

    assert result["status"] == "insufficient_evidence"
    assert result["sources"] == []


def test_non_exhaustive_identifier_heading_triggers_bounded_expansion(principal):
    anchor = RetrievedChunk(
        content="AC-2 ACCOUNT MANAGEMENT\na. Define accounts;\nb. Assign managers;",
        metadata={
            "document_id": "doc-nist",
            "source": "NIST.SP.800-53r5.pdf",
            "file_type": "pdf",
            "chunk_id": "p46-0",
            "page_number": 46,
            "chunk_index": 0,
        },
        distance=0.4,
        relevance_score=-1.2,
        cosine_similarity=0.6,
        score_type="reranker_logit",
    )
    c_f = RetrievedChunk(
        content="f. Create, enable, modify, disable, and remove accounts;",
        metadata=dict(anchor.metadata, chunk_id="p46-1", chunk_index=1),
        distance=1.0,
        relevance_score=0.0,
        score_type="context_continuation",
    )
    c_j = RetrievedChunk(
        content="j. Review accounts for compliance;",
        metadata=dict(anchor.metadata, chunk_id="p46-2", chunk_index=2),
        distance=1.0,
        relevance_score=0.0,
        score_type="context_continuation",
    )
    retrieval = Mock()
    retrieval.search.return_value = [anchor]
    retrieval.expand_authorized_neighbors.return_value = [anchor, c_f, c_j]
    answer_generator = Mock(return_value=("AC-2(f) and AC-2(j) [S2] [S3]", []))

    query = "How does AC-2 handle creating, disabling, and reviewing accounts?"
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
    retrieval.expand_authorized_neighbors.assert_called_once_with(
        query,
        [anchor],
        principal,
        max_expansion=2,
    )
    passed = answer_generator.call_args[0][1]
    assert [c.metadata["chunk_id"] for c in passed] == ["p46-0", "p46-1", "p46-2"]


def test_non_exhaustive_ac1_middle_chunk_expansion(principal):
    c0 = RetrievedChunk(
        content="AC-1 POLICY AND PROCEDURES\na. Develop policy;",
        metadata={
            "document_id": "doc-nist",
            "source": "NIST.SP.800-53r5.pdf",
            "file_type": "pdf",
            "chunk_id": "p45-0",
            "page_number": 45,
            "chunk_index": 0,
        },
        distance=0.4,
        relevance_score=0.64,
        score_type="reranker_logit",
    )
    c1 = RetrievedChunk(
        content="b. Designate official;\nc. Review and update policy;",
        metadata=dict(c0.metadata, chunk_id="p45-1", chunk_index=1),
        distance=1.0,
        relevance_score=0.0,
        score_type="context_continuation",
    )
    c2 = RetrievedChunk(
        content="Discussion: Policy reflects requirements.",
        metadata=dict(c0.metadata, chunk_id="p45-2", chunk_index=2),
        distance=0.4,
        relevance_score=2.42,
        score_type="reranker_logit",
    )
    retrieval = Mock()
    retrieval.search.return_value = [c0, c2]
    retrieval.expand_authorized_neighbors.return_value = [c0, c1, c2]
    answer_generator = Mock(return_value=("a, b, c [S1] [S2]", []))

    query = "What is required by AC-1 Policy and Procedures?"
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
    retrieval.expand_authorized_neighbors.assert_called_once_with(
        query,
        [c0, c2],
        principal,
        max_expansion=2,
    )
    passed = answer_generator.call_args[0][1]
    assert [c.metadata["chunk_id"] for c in passed] == ["p45-0", "p45-1", "p45-2"]


def test_prose_identifier_mention_without_heading_skips_expansion(principal):
    prose_chunk = RetrievedChunk(
        content="As noted previously, organizations align reviews with AC-2 every quarter.",
        metadata={
            "document_id": "doc-other",
            "source": "guide.pdf",
            "file_type": "pdf",
            "chunk_id": "g-1",
            "page_number": 10,
            "chunk_index": 0,
        },
        distance=0.35,
        relevance_score=1.1,
        score_type="reranker_logit",
    )
    retrieval = Mock()
    retrieval.search.return_value = [prose_chunk]
    execute_rag_workflow(
        "How often do reviews align with AC-2?",
        principal,
        5,
        retrieval,
        object(),
        Mock(return_value=object()),
        Mock(return_value=("Every quarter [S1]", [])),
    )
    retrieval.expand_authorized_neighbors.assert_not_called()


def test_workflow_expands_orphaned_heading_for_non_first_chunk(principal):
    table_chunk = RetrievedChunk(
        content="TABLE C-1: AC-2(3) DISABLE ACCOUNTS S",
        metadata={
            "document_id": "doc-std",
            "source": "standard.pdf",
            "file_type": "pdf",
            "chunk_id": "p456-1",
            "page_number": 456,
            "chunk_index": 1,
        },
        distance=0.2,
        relevance_score=6.7,
        score_type="reranker_logit",
    )
    heading_chunk = RetrievedChunk(
        content="Related Controls: None.\n(3) ACCOUNT MANAGEMENT | DISABLE ACCOUNTS",
        metadata={
            "document_id": "doc-std",
            "source": "standard.pdf",
            "file_type": "pdf",
            "chunk_id": "p47-4",
            "page_number": 47,
            "chunk_index": 4,
        },
        distance=0.3,
        relevance_score=2.0,
        score_type="reranker_logit",
    )
    body_chunk = RetrievedChunk(
        content="(a) Have expired;\n(b) Are no longer associated with a user;",
        metadata={
            "document_id": "doc-std",
            "source": "standard.pdf",
            "file_type": "pdf",
            "chunk_id": "p48-0",
            "page_number": 48,
            "chunk_index": 0,
        },
        distance=1.0,
        relevance_score=0.0,
        score_type="context_continuation",
    )
    retrieval = Mock()
    retrieval.search.return_value = [table_chunk, heading_chunk]
    retrieval.expand_orphaned_heading_neighbors.return_value = [
        table_chunk,
        heading_chunk,
        body_chunk,
    ]
    answer_generator = Mock(return_value=("Disable accounts that have expired [S3].", []))

    query = "What are the requirements of AC-2(3) Disable Accounts?"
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
    retrieval.expand_orphaned_heading_neighbors.assert_called_once_with(
        query,
        [table_chunk, heading_chunk],
        principal,
        max_per_anchor=2,
    )
    passed = answer_generator.call_args[0][1]
    assert [c.metadata["chunk_id"] for c in passed] == ["p456-1", "p47-4", "p48-0"]


def test_workflow_does_not_expand_heading_for_unrelated_words_with_sub_id(principal):
    anchor = RetrievedChunk(
        content="(3) ACCOUNT MANAGEMENT | DISABLE ACCOUNTS\nDisable expired accounts.",
        metadata={
            "document_id": "doc-nist",
            "source": "NIST.SP.800-53r5.pdf",
            "file_type": "pdf",
            "chunk_id": "p47-4",
            "page_number": 47,
            "chunk_index": 4,
        },
        distance=0.5,
        relevance_score=-1.5,
        score_type="reranker_logit",
    )
    retrieval = Mock()
    retrieval.search.return_value = [anchor]
    execute_rag_workflow(
        "What financial penalty applies to AU-2(3)?",
        principal,
        5,
        retrieval,
        object(),
        Mock(return_value=object()),
        Mock(return_value=("[[INSUFFICIENT_EVIDENCE]]", [])),
    )
    retrieval.expand_authorized_neighbors.assert_not_called()
    retrieval.expand_orphaned_heading_neighbors.assert_not_called()


def test_workflow_commentary_request_uses_bounded_expanded_budget(principal):
    anchor = RetrievedChunk(
        content=(
            "(7) ACCOUNT MANAGEMENT | PRIVILEGED USER ACCOUNTS\n"
            "(a) Establish privileged user accounts;"
        ),
        metadata={
            "document_id": "doc-nist",
            "source": "NIST.SP.800-53r5.pdf",
            "file_type": "pdf",
            "chunk_id": "p48-3",
            "page_number": 48,
            "chunk_index": 3,
        },
        distance=0.3,
        relevance_score=0.86,
        score_type="reranker_logit",
    )
    retrieval = Mock()
    retrieval.search.return_value = [anchor]
    retrieval.expand_authorized_neighbors.return_value = [anchor]
    answer_generator = Mock(return_value=("Discussion and related controls [S1].", []))

    query = "For AC-2(7) Privileged User Accounts, show the discussion and related controls."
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
    retrieval.expand_authorized_neighbors.assert_called_once_with(
        query,
        [anchor],
        principal,
        max_expansion=4,
    )


def test_workflow_routes_subsection_inventory_separately(principal):
    anchor = RetrievedChunk(
        content="POL-1 ACCESS GOVERNANCE\na. Establish accounts;",
        metadata={
            "document_id": "doc-pol",
            "source": "policy.pdf",
            "file_type": "pdf",
            "chunk_id": "p10-0",
            "page_number": 10,
            "chunk_index": 0,
        },
        distance=0.2,
        relevance_score=2.0,
        score_type="reranker_logit",
    )
    child = RetrievedChunk(
        content="(1) ACCESS GOVERNANCE | AUTOMATED PROVISIONING",
        metadata=dict(anchor.metadata, chunk_id="p11-0", page_number=11),
        distance=1.0,
        relevance_score=0.0,
        score_type="section_inventory",
    )
    retrieval = Mock()
    retrieval.search.return_value = [anchor]
    retrieval.collect_section_subsection_inventory.return_value = [anchor, child]
    answer_generator = Mock(return_value=("POL-1(1) Automated Provisioning [S2]", []))

    query = "Enumerate every POL-1 Access Governance control enhancement in order."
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
    retrieval.collect_section_subsection_inventory.assert_called_once_with(
        query,
        [anchor],
        principal,
    )
    retrieval.expand_authorized_neighbors.assert_not_called()
    assert [c.metadata["chunk_id"] for c in answer_generator.call_args[0][1]] == [
        "p10-0",
        "p11-0",
    ]


def test_workflow_propagates_truncated_inventory_notice(principal):
    from app.retrieval.chroma_store import SectionInventoryResult

    anchor = RetrievedChunk(
        content="POL-1 ACCESS GOVERNANCE\na. Establish accounts;",
        metadata={
            "document_id": "doc-pol",
            "source": "policy.pdf",
            "file_type": "pdf",
            "chunk_id": "p10-0",
            "page_number": 10,
            "chunk_index": 0,
        },
        distance=0.2,
        relevance_score=2.0,
        score_type="reranker_logit",
    )
    retrieval = Mock()
    retrieval.search.return_value = [anchor]
    retrieval.collect_section_subsection_inventory_with_status.return_value = (
        SectionInventoryResult(
            chunks=[anchor],
            complete=False,
            truncated=True,
            truncation_reason="max_scan_pages",
            scanned_chunks=12,
            stop_boundary_found=False,
        )
    )
    answer_generator = Mock(return_value=("Inventory may be incomplete [S1].", []))

    execute_rag_workflow(
        "Enumerate every POL-1 enhancement in order.",
        principal,
        5,
        retrieval,
        object(),
        Mock(return_value=object()),
        answer_generator,
    )

    kwargs = answer_generator.call_args.kwargs
    assert "context_note" in kwargs
    assert "max_scan_pages" in kwargs["context_note"]
    assert "incomplete" in kwargs["context_note"].lower()

    # Complete inventory does NOT pass a truncation context_note.
    retrieval.collect_section_subsection_inventory_with_status.return_value = (
        SectionInventoryResult(
            chunks=[anchor],
            complete=True,
            truncated=False,
            truncation_reason=None,
            scanned_chunks=4,
            stop_boundary_found=True,
        )
    )
    answer_generator.reset_mock()
    execute_rag_workflow(
        "Enumerate every POL-1 enhancement in order.",
        principal,
        5,
        retrieval,
        object(),
        Mock(return_value=object()),
        answer_generator,
    )
    assert "context_note" not in answer_generator.call_args.kwargs
