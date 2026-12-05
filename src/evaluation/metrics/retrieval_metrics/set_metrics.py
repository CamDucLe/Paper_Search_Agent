from __future__ import annotations

from collections.abc import Mapping, Sequence

from src.evaluation.metrics.retrieval_metrics.ir_metrics import retrieval_metrics

DEFAULT_K_VALUES = (5, 10, 20)


def is_coverage_metric(name: str) -> bool:
    """Whether a metric stays unbiased when gold is a random sample of the true set.

    Recall only counts gold papers that were found, so a uniform random subset of
    the relevant papers gives an unbiased estimate of full-set recall. Precision,
    F1, hit rate, MRR and nDCG treat every unlabelled paper as wrong, so against a
    sampled or partial gold set they are lower bounds.
    """
    return name in {"recall", "weighted_recall"} or name.startswith("recall@")


def result_set_metrics(
    returned_ids: Sequence[str],
    gold_ids: Sequence[str],
    *,
    gold_weights: Mapping[str, float] | None = None,
    k_values: Sequence[int] = DEFAULT_K_VALUES,
) -> dict[str, float]:
    """Score one ranked result list that the agent returned as a bounded set.

    The agent returns at most ``target_papers`` papers, so precision and recall
    are computed over the returned set instead of fixed cutoffs such as @100.
    Duplicate IDs count once. An empty result gives zero scores; callers should
    report the returned count next to them. ``gold_weights`` default to equal
    weights and are normalised to sum to 1.
    """
    gold = list(dict.fromkeys(gold_ids))
    if not gold:
        raise ValueError("Gold ID list must not be empty.")
    weights = _normalised_weights(gold, gold_weights)
    ranked = list(dict.fromkeys(returned_ids))
    gold_set = set(gold)
    found = [paper_id for paper_id in ranked if paper_id in gold_set]

    recall = len(found) / len(gold)
    precision = len(found) / len(ranked) if ranked else 0.0
    ranking = retrieval_metrics(ranked, dict.fromkeys(gold, 1), k_values)

    metrics = {
        "recall": recall,
        "weighted_recall": sum(weights[paper_id] for paper_id in found),
        "precision": precision,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "hit": 1.0 if found else 0.0,
        "mrr": ranking["mrr"],
    }
    for k in dict.fromkeys(k_values):
        metrics[f"recall@{k}"] = ranking[f"recall@{k}"]
        metrics[f"ndcg@{k}"] = ranking[f"ndcg@{k}"]
    return metrics


def _normalised_weights(
    gold: Sequence[str], gold_weights: Mapping[str, float] | None
) -> dict[str, float]:
    if gold_weights is None:
        return {paper_id: 1 / len(gold) for paper_id in gold}
    missing = [paper_id for paper_id in gold if paper_id not in gold_weights]
    if missing:
        raise ValueError(f"Missing gold weights for: {', '.join(missing[:3])}.")
    values = {paper_id: gold_weights[paper_id] for paper_id in gold}
    if any(weight < 0 for weight in values.values()):
        raise ValueError("Gold weights must be non-negative.")
    total = sum(values.values())
    if total <= 0:
        raise ValueError("Gold weights must have a positive sum.")
    return {paper_id: weight / total for paper_id, weight in values.items()}
