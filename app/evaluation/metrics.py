"""Deterministic retrieval and citation evaluation metrics."""

import math
import re
from collections.abc import Iterable


def evaluate_retrieval(
    expected_relevant_ids: Iterable[str],
    retrieved_ids: Iterable[str],
    k: int = 5,
) -> dict:
    """Calculate Recall@K, Precision@K, MRR, and binary nDCG@K."""

    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer.")

    expected = {item for item in expected_relevant_ids if isinstance(item, str) and item.strip()}

    retrieved = []
    seen = set()

    for item in retrieved_ids:
        if isinstance(item, str) and item.strip() and item not in seen:
            retrieved.append(item)
            seen.add(item)

    ranked = retrieved[:k]
    relevant_count = len(expected.intersection(ranked))

    recall = relevant_count / len(expected) if expected else None
    precision = relevant_count / k

    reciprocal_rank = 0.0
    for rank, item in enumerate(ranked, start=1):
        if item in expected:
            reciprocal_rank = 1.0 / rank
            break

    dcg = sum(
        1.0 / math.log2(rank + 1) for rank, item in enumerate(ranked, start=1) if item in expected
    )

    ideal_relevant_count = min(len(expected), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_relevant_count + 1))

    ndcg = dcg / idcg if idcg else 0.0

    return {
        "k": k,
        "expected_relevant": len(expected),
        "retrieved": len(ranked),
        "relevant_retrieved": relevant_count,
        "recall_at_k": recall,
        "precision_at_k": precision,
        "mrr": reciprocal_rank,
        "ndcg_at_k": ndcg,
    }


def evaluate_citations(answer: str, valid_source_ids: Iterable[str]) -> dict:
    """Measure citation identifier validity, not semantic claim support."""

    if not isinstance(answer, str):
        raise ValueError("answer must be a string.")

    valid_ids = {
        item for item in valid_source_ids if isinstance(item, str) and re.fullmatch(r"S\d+", item)
    }

    citations = re.findall(r"\[(S\d+)\]", answer)
    invalid_ids = sorted({citation for citation in citations if citation not in valid_ids})
    valid_count = sum(citation in valid_ids for citation in citations)

    total = len(citations)

    return {
        "citation_count": total,
        "valid_citation_count": valid_count,
        "invalid_citation_ids": invalid_ids,
        "citation_precision": valid_count / total if total else 0.0,
        "has_citations": total > 0,
        "all_citations_valid": total > 0 and valid_count == total,
    }
