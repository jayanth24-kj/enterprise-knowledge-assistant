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
