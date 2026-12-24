"""Tests for deterministic RAG evaluation metrics."""

import pytest

from app.evaluation.metrics import evaluate_citations, evaluate_retrieval


def test_retrieval_metrics_for_perfect_ranking():
    result = evaluate_retrieval(["a", "b"], ["a", "b", "c"], k=3)

    assert result["recall_at_k"] == 1.0
    assert result["precision_at_k"] == pytest.approx(2 / 3)
    assert result["mrr"] == 1.0
    assert result["ndcg_at_k"] == 1.0


def test_retrieval_metrics_detect_relevant_chunk_at_second_position():
    result = evaluate_retrieval(["b"], ["x", "b", "y"], k=3)

    assert result["recall_at_k"] == 1.0
    assert result["precision_at_k"] == pytest.approx(1 / 3)
    assert result["mrr"] == 0.5
    assert result["ndcg_at_k"] == pytest.approx(1 / 1.5849625007)


def test_retrieval_metrics_for_no_relevant_results():
    result = evaluate_retrieval(["expected"], ["other"], k=5)

    assert result["recall_at_k"] == 0.0
    assert result["precision_at_k"] == 0.0
    assert result["mrr"] == 0.0
    assert result["ndcg_at_k"] == 0.0


def test_unanswerable_case_has_undefined_recall():
    result = evaluate_retrieval([], ["chunk-a"], k=5)

    assert result["recall_at_k"] is None
    assert result["precision_at_k"] == 0.0
    assert result["mrr"] == 0.0


def test_duplicate_retrieved_ids_do_not_inflate_metrics():
    result = evaluate_retrieval(["a", "b"], ["a", "a", "a"], k=3)

    assert result["retrieved"] == 1
    assert result["relevant_retrieved"] == 1
    assert result["recall_at_k"] == 0.5


@pytest.mark.parametrize("k", [0, -1, True, 1.5])
def test_invalid_k_is_rejected(k):
    with pytest.raises(ValueError):
        evaluate_retrieval(["a"], ["a"], k=k)


def test_valid_citations_are_counted():
    result = evaluate_citations(
        "The desk is open weekdays [S1]. Processing takes five minutes [S2].",
        ["S1", "S2"],
    )

    assert result["citation_count"] == 2
    assert result["valid_citation_count"] == 2
    assert result["citation_precision"] == 1.0
    assert result["all_citations_valid"] is True


def test_fabricated_citations_are_detected():
    result = evaluate_citations(
        "The policy applies [S1]. Another claim [S99].",
        ["S1"],
    )

    assert result["citation_count"] == 2
    assert result["valid_citation_count"] == 1
    assert result["invalid_citation_ids"] == ["S99"]
    assert result["citation_precision"] == 0.5
    assert result["all_citations_valid"] is False


def test_missing_citations_are_reported():
    result = evaluate_citations("No sources were cited.", ["S1"])

    assert result["citation_count"] == 0
    assert result["citation_precision"] == 0.0
    assert result["has_citations"] is False


def test_invalid_answer_type_is_rejected():
    with pytest.raises(ValueError):
        evaluate_citations(None, ["S1"])
