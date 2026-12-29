"""Tests for benchmark case scoring."""

from app.evaluation.benchmark import evaluate_benchmark_case


def test_answerable_case_passes_when_all_expected_evidence_is_retrieved():
    result = evaluate_benchmark_case(True, ["a", "b"], ["a", "b", "c"], 5)

    assert result["passed"] is True
    assert result["metrics"]["recall_at_k"] == 1.0


def test_answerable_case_fails_when_expected_evidence_is_missing():
    result = evaluate_benchmark_case(True, ["a", "b"], ["a", "c"], 5)

    assert result["passed"] is False
    assert result["metrics"]["recall_at_k"] == 0.5


def test_unanswerable_case_with_irrelevant_retrieval_is_not_scored_as_failure():
    result = evaluate_benchmark_case(False, [], ["irrelevant-a", "irrelevant-b"], 5)

    assert result == {"passed": None, "metrics": None}


def test_unanswerable_case_with_no_retrieval_is_not_scored_as_success():
    result = evaluate_benchmark_case(False, [], [], 5)

    assert result == {"passed": None, "metrics": None}
