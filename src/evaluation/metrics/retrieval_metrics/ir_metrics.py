from __future__ import annotations

import math
from collections.abc import Mapping, Sequence


def retrieval_metrics(
    ranked_document_ids: Sequence[str],
    relevance_by_document: Mapping[str, int],
    k_values: Sequence[int] = (5, 10, 20, 100),
) -> dict[str, float]:
    """Calculate macro-ready metrics for one ranked query result.

    Precision uses ``k`` as its denominator, even when fewer than ``k``
    documents are returned. Duplicate document IDs are ignored after their
    first occurrence so they cannot increase a score.
    """
    ks = tuple(dict.fromkeys(k_values))
    if not ks or any(k <= 0 for k in ks):
        raise ValueError("k_values must contain positive integers.")
    if any(not isinstance(grade, int) or grade < 0 for grade in relevance_by_document.values()):
        raise ValueError("Relevance grades must be non-negative integers.")

    ranked_ids = _deduplicate(ranked_document_ids)
    relevant = {
        document_id: grade
        for document_id, grade in relevance_by_document.items()
        if grade > 0
    }
    relevant_count = len(relevant)
    output: dict[str, float] = {}

    for k in ks:
        top_k = ranked_ids[:k]
        relevant_hits = sum(document_id in relevant for document_id in top_k)
        precision = relevant_hits / k
        recall = relevant_hits / relevant_count if relevant_count else 0.0
        output[f"precision@{k}"] = precision
        output[f"recall@{k}"] = recall
        output[f"f1@{k}"] = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        output[f"ndcg@{k}"] = _ndcg(top_k, relevant, k)

    reciprocal_rank = next(
        (
            1.0 / rank
            for rank, document_id in enumerate(ranked_ids, start=1)
            if document_id in relevant
        ),
        0.0,
    )
    output["mrr"] = reciprocal_rank
    output["map@100"] = _average_precision(ranked_ids, relevant, 100)
    return output


def _deduplicate(document_ids: Sequence[str]) -> list[str]:
    seen = set()
    unique_ids = []
    for document_id in document_ids:
        if document_id not in seen:
            seen.add(document_id)
            unique_ids.append(document_id)
    return unique_ids


def _dcg(grades: Sequence[int]) -> float:
    return sum(
        (2**grade - 1) / math.log2(rank + 1)
        for rank, grade in enumerate(grades, start=1)
    )


def _ndcg(
    ranked_ids: Sequence[str], relevant: Mapping[str, int], k: int
) -> float:
    actual = [relevant.get(document_id, 0) for document_id in ranked_ids[:k]]
    ideal = sorted(relevant.values(), reverse=True)[:k]
    ideal_dcg = _dcg(ideal)
    return _dcg(actual) / ideal_dcg if ideal_dcg else 0.0


def _average_precision(
    ranked_ids: Sequence[str], relevant: Mapping[str, int], k: int
) -> float:
    if not relevant:
        return 0.0
    hits = 0
    precision_sum = 0.0
    for rank, document_id in enumerate(ranked_ids[:k], start=1):
        if document_id in relevant:
            hits += 1
            precision_sum += hits / rank
    return precision_sum / min(len(relevant), k)
