import pytest

from src.evaluation.metrics.retrieval_metrics.set_metrics import (
    is_coverage_metric,
    result_set_metrics,
)


def test_set_metrics_score_the_returned_set_not_fixed_cutoffs():
    metrics = result_set_metrics(["x", "g1", "y", "g2"], ["g1", "g2", "g3", "g4"])

    assert metrics["recall"] == 0.5
    assert metrics["precision"] == 0.5
    assert metrics["f1"] == 0.5
    assert metrics["hit"] == 1.0
    assert metrics["mrr"] == 0.5
    assert metrics["recall@5"] == 0.5
    assert metrics["recall@10"] == 0.5
    assert "precision@100" not in metrics and "map@100" not in metrics


def test_recall_at_k_only_counts_the_top_ranks():
    metrics = result_set_metrics(["a", "b", "c", "d", "e", "g1"], ["g1", "g2"])

    assert metrics["recall@5"] == 0.0
    assert metrics["recall@10"] == 0.5


def test_duplicates_count_once_and_empty_results_score_zero():
    duplicated = result_set_metrics(["g1", "g1", "g1"], ["g1", "g2"])
    empty = result_set_metrics([], ["g1"])

    assert duplicated["precision"] == 1.0
    assert duplicated["recall"] == 0.5
    assert all(value == 0.0 for value in empty.values())


def test_weighted_recall_uses_normalised_gold_weights():
    metrics = result_set_metrics(["g1"], ["g1", "g2"], gold_weights={"g1": 3, "g2": 1})

    assert metrics["recall"] == 0.5
    assert metrics["weighted_recall"] == 0.75


def test_invalid_gold_or_weights_fail_instead_of_scoring():
    with pytest.raises(ValueError, match="must not be empty"):
        result_set_metrics(["a"], [])
    with pytest.raises(ValueError, match="Missing gold weights"):
        result_set_metrics(["a"], ["g1"], gold_weights={"other": 1})
    with pytest.raises(ValueError, match="positive sum"):
        result_set_metrics(["a"], ["g1"], gold_weights={"g1": 0})


def test_only_recall_family_is_marked_as_coverage():
    assert is_coverage_metric("recall")
    assert is_coverage_metric("weighted_recall")
    assert is_coverage_metric("recall@10")
    assert not any(is_coverage_metric(n) for n in ("precision", "f1", "hit", "mrr", "ndcg@10"))
