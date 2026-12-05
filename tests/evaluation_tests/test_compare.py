import json

import pytest

from src.evaluation.compare import Arm, bootstrap_ci, compare, load_arm, to_markdown


def arm(label, recalls, verified=None):
    rows = {
        f"q{i}": {
            "metrics": {"recall": r, "hit": float(r > 0), "precision": r, "mrr": r},
            "metrics_verified_only": None
            if verified is None
            else {"recall": verified[i], "hit": 0.0, "precision": 0.0, "mrr": 0.0},
            "returned": [1, 2],
            "latency_seconds": 1.0,
            "llm_calls": 2,
        }
        for i, r in enumerate(recalls)
    }
    return Arm(label, {"agent": {"label": label}}, rows, False)


def test_bootstrap_interval_brackets_the_mean_and_is_degenerate_for_constants():
    mean, low, high = bootstrap_ci([0.0, 0.2, 0.4, 0.6], resamples=2000)
    assert low <= mean <= high
    assert bootstrap_ci([0.5] * 5) == (0.5, 0.5, 0.5)
    with pytest.raises(ValueError, match="empty"):
        bootstrap_ci([])


def test_compare_reports_paired_differences_against_the_first_arm():
    report = compare([arm("base", [0.0, 0.1, 0.2]), arm("new", [0.1, 0.1, 0.4])], ["recall"])

    difference = report["arms"][1]["difference"]["recall"]
    assert difference["mean"] == pytest.approx(0.1)
    assert (difference["wins"], difference["ties"], difference["losses"]) == (2, 1, 0)
    assert "new" in to_markdown(report, ["recall"])


def test_compare_rejects_runs_over_different_queries():
    other = arm("other", [0.1, 0.2])
    with pytest.raises(ValueError, match="same queries"):
        compare([arm("base", [0.1, 0.2, 0.3]), other])


def test_load_arm_reads_a_run_directory_and_the_verified_view(tmp_path):
    row = {
        "query_id": "q1",
        "metrics": {"recall": 0.5},
        "metrics_verified_only": {"recall": 0.25},
        "returned": [],
        "latency_seconds": 1.0,
        "llm_calls": 1,
    }
    (tmp_path / "summary.json").write_text(json.dumps({"agent": {"label": "run"}}))
    (tmp_path / "results.jsonl").write_text(json.dumps(row) + "\n")

    plain = load_arm(str(tmp_path))
    verified = load_arm(f"{tmp_path}@verified")

    assert plain.values("recall", ["q1"]) == [0.5]
    assert verified.values("recall", ["q1"]) == [0.25]
    assert verified.label == "run (verified quotes only)"
