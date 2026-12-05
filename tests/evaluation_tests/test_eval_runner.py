import json

import pytest

from src.agent.models import AgentResult, JudgedPaper, Paper, RelevanceLevel
from src.evaluation.runner import (
    EvaluationDataset,
    evaluate_query,
    latest_dataset_path,
    load_dataset,
    run_evaluation,
    select_records,
)


class FakeAgent:
    """Returns the arXiv papers it is told to for each query; records what it was asked."""

    def __init__(self, returns, fail_on=None):
        self.returns = returns
        self.fail_on = fail_on
        self.queries = []

    def search(self, query):
        self.queries.append(query)
        if query == self.fail_on:
            raise RuntimeError("provider down")
        papers = tuple(
            JudgedPaper(
                paper=Paper(
                    paper_id=paper_id,
                    title=f"Title {paper_id}",
                    abstract="",
                    year=2024,
                    source="arxiv",
                    aliases=(f"arxiv:{paper_id}",),
                ),
                relevance=RelevanceLevel.HIGHLY_RELEVANT,
                rationale="Match.",
            )
            for paper_id in self.returns[query]
        )
        return AgentResult(
            query=query,
            papers=papers,
            iterations=1,
            stop_reason="Reached target.",
            evidence=("trace",),
        )


def record(query_id, gold, *, complete=True, category="topic", benchmark="scholarquest"):
    return {
        "benchmark": benchmark,
        "split": "scholarquest-100",
        "query_id": query_id,
        "query": f"query {query_id}",
        "gold_ids": gold,
        "gold_id_weights": [{"gold_id": g, "weight": 1 / len(gold)} for g in gold] or None,
        "source": "arxiv",
        "gold_ids_complete": complete,
        "category": category,
        "source_url": "https://example.test",
        "gold_papers": [],
    }


def dataset(tmp_path, records):
    path = tmp_path / "evaluation_dataset.json"
    path.write_text(
        json.dumps({"schema_version": 1, "created_at": "now", "records": records}),
        encoding="utf-8",
    )
    return load_dataset(path)


def test_evaluate_query_scores_matches_and_records_unmatched_papers():
    result = evaluate_query(
        record("q1", ["2401.1", "2401.2"]),
        FakeAgent({"query q1": ["2401.1", "2999.9"]}),
    )

    assert result.metrics["recall"] == 0.5
    assert result.metrics["precision"] == 0.5
    assert result.matched_count == 1
    assert [p["matched_gold_id"] for p in result.returned] == ["2401.1", None]
    assert result.stop_reason == "Reached target."


def test_selection_samples_reproducibly_and_skips_queries_without_gold():
    records = [record(f"q{i}", [f"2401.{i}"]) for i in range(10)] + [record("empty", [])]

    first = select_records(records, "scholarquest", query_limit=3, seed=7)
    again = select_records(records, "scholarquest", query_limit=3, seed=7)
    everything = select_records(records, "scholarquest", query_limit=None)

    assert [r["query_id"] for r in first.records] == [r["query_id"] for r in again.records]
    assert len(first.records) == 3
    assert (first.available, first.skipped_no_gold) == (11, 1)
    assert len(everything.records) == 10
    assert "empty" not in {r["query_id"] for r in everything.records}


def test_selection_rejects_bad_inputs():
    with pytest.raises(ValueError, match="positive"):
        select_records([record("q", ["a"])], "scholarquest", query_limit=0)
    with pytest.raises(ValueError, match="no records for benchmark"):
        select_records([record("q", ["a"])], "paper-finding-bench", query_limit=1)
    with pytest.raises(ValueError, match="has gold IDs"):
        select_records([record("q", [])], "scholarquest", query_limit=1)


def test_run_writes_summary_with_separated_metric_groups_and_unique_dirs(tmp_path):
    records = [
        record("q1", ["2401.1"], complete=True, category="a"),
        record("q2", ["2401.2", "2401.3"], complete=False, category="b"),
    ]
    data = dataset(tmp_path, records)
    agent = FakeAgent({"query q1": ["2401.1"], "query q2": ["2401.2", "9.9"]})
    selection = select_records(data.records, "scholarquest", query_limit=None)

    kwargs = dict(
        benchmark="scholarquest",
        agent_info={"model": "fake"},
        output_dir=tmp_path / "out",
        query_limit=None,
        seed=0,
    )
    run_dir = run_evaluation(data, selection, agent, **kwargs)
    other = run_evaluation(data, selection, agent, **kwargs)

    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (run_dir / "results.jsonl").read_text().splitlines()]
    assert run_dir != other
    assert summary["selection"]["query_count"] == 2
    assert summary["coverage_metrics"]["recall"] == pytest.approx((1.0 + 0.5) / 2)
    assert "precision" in summary["lower_bound_metrics"]
    assert "precision" not in summary["coverage_metrics"]
    assert summary["complete_gold_metrics"]["query_count"] == 1
    assert summary["complete_gold_metrics"]["metrics"]["precision"] == 1.0
    assert set(summary["by_category"]) == {"a", "b"}
    assert summary["agent"] == {"model": "fake"}
    assert [row["query_id"] for row in rows] == ["q1", "q2"]


def test_failure_is_raised_and_completed_queries_are_kept(tmp_path):
    data = dataset(tmp_path, [record("q1", ["2401.1"]), record("q2", ["2401.2"])])
    agent = FakeAgent({"query q1": ["2401.1"]}, fail_on="query q2")
    selection = select_records(data.records, "scholarquest", query_limit=None)

    with pytest.raises(RuntimeError, match="provider down"):
        run_evaluation(
            data,
            selection,
            agent,
            benchmark="scholarquest",
            agent_info={},
            output_dir=tmp_path / "out",
            query_limit=None,
            seed=0,
        )

    [run_dir] = list((tmp_path / "out").iterdir())
    assert [json.loads(line)["query_id"] for line in (run_dir / "results.jsonl").read_text().splitlines()] == ["q1"]
    assert not (run_dir / "summary.json").exists()


def test_dataset_loading_validates_schema_and_finds_the_newest_run(tmp_path):
    for name in ("normalized-20260101T000000Z-aaaa", "normalized-20260202T000000Z-bbbb"):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "evaluation_dataset.json").write_text("{}", encoding="utf-8")

    assert latest_dataset_path(tmp_path).parent.name == "normalized-20260202T000000Z-bbbb"
    with pytest.raises(ValueError, match="Unsupported dataset schema"):
        load_dataset(latest_dataset_path(tmp_path))
    with pytest.raises(FileNotFoundError, match="No normalized dataset"):
        latest_dataset_path(tmp_path / "missing")
    assert isinstance(dataset(tmp_path, [record("q", ["a"])]), EvaluationDataset)
