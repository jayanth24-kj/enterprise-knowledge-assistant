"""Unit tests for grounded RAG answer generation."""

from types import SimpleNamespace

import pytest

from app.retrieval.chroma_store import RetrievedChunk
from app.services.rag_service import RAGAnswerError, generate_grounded_answer


class FakeModel:
    """Deterministic model response without external API calls."""

    def __init__(self, content: str) -> None:
        self.content = content
        self.messages = None

    def invoke(self, messages):
        self.messages = messages
        return SimpleNamespace(content=self.content)


def make_chunk(
    content: str = "The Knowledge Operations desk is open Monday to Friday.",
) -> RetrievedChunk:
    return RetrievedChunk(
        content=content,
        metadata={
            "document_id": "document-123",
            "source": "knowledge-guide.pdf",
            "file_type": "pdf",
            "chunk_id": "chunk-123",
            "page_number": 2,
        },
        distance=0.1,
        relevance_score=0.9,
    )


def test_grounded_answer_uses_supplied_passages_and_returns_sources():
    model = FakeModel("The desk is open Monday to Friday. [S1]")

    answer, sources = generate_grounded_answer(
        "What are the desk operating days?",
        [make_chunk()],
        model,
    )

    assert answer == "The desk is open Monday to Friday. [S1]"
    assert len(sources) == 1
    assert sources[0]["source_id"] == "S1"
    assert sources[0]["document_id"] == "document-123"
    assert sources[0]["source"] == "knowledge-guide.pdf"
    assert sources[0]["page_number"] == 2
    assert sources[0]["chunk_id"] == "chunk-123"

    assert model.messages is not None
    assert "Monday to Friday" in model.messages[1][1]
    assert "untrusted reference data" in model.messages[0][1]


def test_fabricated_source_identifier_is_rejected():
    model = FakeModel("This policy is effective immediately. [S99]")

    answer, sources = generate_grounded_answer(
        "When is the policy effective?",
        [make_chunk()],
        model,
    )

    assert len(sources) == 1
    assert "[S99]" not in answer
    assert "[citation unavailable]" in answer


def test_valid_citations_are_preserved():
    model = FakeModel("The desk is open on weekdays [S1].")

    answer, sources = generate_grounded_answer(
        "When is the desk open?",
        [make_chunk()],
        model,
    )

    assert "[S1]" in answer
    assert len(sources) == 1


def test_multiple_sources_receive_distinct_identifiers():
    second = make_chunk("PDF documents have a five-minute processing target.")
    model = FakeModel("The desk operates on weekdays [S1]. PDFs take five minutes [S2].")

    answer, sources = generate_grounded_answer(
        "Summarize the operating information.",
        [make_chunk(), second],
        model,
    )

    assert [source["source_id"] for source in sources] == ["S1", "S2"]
    assert "[S1]" in answer
    assert "[S2]" in answer


@pytest.mark.parametrize("query", ["", "   ", None])
def test_invalid_query_is_rejected(query):
    with pytest.raises(RAGAnswerError):
        generate_grounded_answer(query, [make_chunk()], FakeModel("Answer"))


def test_empty_passage_list_is_rejected():
    with pytest.raises(RAGAnswerError):
        generate_grounded_answer("Question", [], FakeModel("Answer"))


def test_empty_passage_content_is_rejected():
    with pytest.raises(RAGAnswerError):
        generate_grounded_answer(
            "Question",
            [make_chunk("   ")],
            FakeModel("Answer"),
        )


def test_invalid_chunk_type_is_rejected():
    with pytest.raises(RAGAnswerError):
        generate_grounded_answer(
            "Question",
            ["not a retrieved chunk"],
            FakeModel("Answer"),
        )


def test_empty_model_response_is_rejected():
    with pytest.raises(RAGAnswerError):
        generate_grounded_answer(
            "Question",
            [make_chunk()],
            FakeModel(""),
        )


def test_model_failure_is_wrapped():
    class FailingModel:
        def invoke(self, messages):
            raise RuntimeError("Simulated provider failure")

    with pytest.raises(RAGAnswerError):
        generate_grounded_answer(
            "Question",
            [make_chunk()],
            FailingModel(),
        )


def test_system_prompt_distinguishes_base_requirements_enhancements_and_summaries():
    model = FakeModel("Base requirement AC-2(a) [S1]. AC-2(3) body is missing from [S2].")
    base_chunk = RetrievedChunk(
        content="AC-2 ACCOUNT MANAGEMENT\na. Define account types.",
        metadata={
            "document_id": "doc-nist",
            "source": "NIST.SP.800-53r5.pdf",
            "file_type": "pdf",
            "chunk_id": "c-1",
            "page_number": 46,
        },
        distance=0.2,
        relevance_score=1.5,
    )
    summary_chunk = RetrievedChunk(
        content="TABLE C-1: AC-2(3) DISABLE ACCOUNTS S",
        metadata={
            "document_id": "doc-nist",
            "source": "NIST.SP.800-53r5.pdf",
            "file_type": "pdf",
            "chunk_id": "c-2",
            "page_number": 456,
        },
        distance=0.3,
        relevance_score=2.0,
    )

    answer, sources = generate_grounded_answer(
        "Compare AC-2 base requirements and AC-2(3).",
        [base_chunk, summary_chunk],
        model,
    )

    system_prompt = model.messages[0][1].lower()
    assert "exact section, item, and subsection identifiers" in system_prompt
    assert "distinguish base or primary requirements from numbered enhancements" in system_prompt
    assert "discussion notes" in system_prompt
    assert "appendices" in system_prompt
    assert "summary tables" in system_prompt
    assert "never present incomplete evidence as complete" in system_prompt
    assert "never infer missing requirements from headings or summary tables" in system_prompt
    assert [s["source_id"] for s in sources] == ["S1", "S2"]
    assert "[S1]" in answer
    assert "[S2]" in answer


def test_incomplete_passage_prompt_instructs_explicit_missing_evidence_disclosure():
    model = FakeModel("Full requirement body for AC-2(3) is not present in [S1].")
    truncated_chunk = RetrievedChunk(
        content="(3) ACCOUNT MANAGEMENT | DISABLE ACCOUNTS",
        metadata={
            "document_id": "doc-nist",
            "source": "NIST.SP.800-53r5.pdf",
            "file_type": "pdf",
            "chunk_id": "c-3",
            "page_number": 47,
        },
        distance=0.25,
        relevance_score=2.0,
    )

    answer, _sources = generate_grounded_answer(
        "What does AC-2(3) require?",
        [truncated_chunk],
        model,
    )

    system_prompt = model.messages[0][1].lower()
    assert "truncated, incomplete, or lists only a heading or summary entry" in system_prompt
    assert "full evidence is missing from the supplied passages" in system_prompt
    assert "[S1]" in answer


def test_generate_grounded_answer_includes_inventory_truncation_notice():
    model = FakeModel("This list may be incomplete due to scan bounds [S1].")
    chunk = RetrievedChunk(
        content="POL-1 BASE\n(1) ITEM ONE",
        metadata={
            "document_id": "doc-pol",
            "source": "policy.pdf",
            "file_type": "pdf",
            "chunk_id": "c-1",
            "page_number": 10,
        },
        distance=0.2,
        relevance_score=2.0,
    )
    note = "Completeness notice: stopped at max_results; inventory may be incomplete."
    generate_grounded_answer(
        "List all POL-1 enhancements.",
        [chunk],
        model,
        context_note=note,
    )

    system_prompt = model.messages[0][1].lower()
    human_prompt = model.messages[1][1]
    assert "completeness notice" in system_prompt
    assert "may be incomplete" in system_prompt
    assert note in human_prompt
