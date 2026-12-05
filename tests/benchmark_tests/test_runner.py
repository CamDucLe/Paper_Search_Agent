import json
from pathlib import Path

from src.benchmark.paper_metadata import PaperMetadata
from src.benchmark.paper_finding_bench import PaperFindingDataset, PaperFindingQuery
from src.benchmark.runner import run_benchmark_pipeline
from src.benchmark.scholar_quest import ScholarQuestDataset, ScholarQuestQuery


def test_runner_saves_two_benchmarks_without_deleting_source_cache(tmp_path, monkeypatch):
    calls: list[tuple[str, Path, str, bool]] = []
    raw_cache_file = tmp_path / "source-cache.json"
    raw_cache_file.write_text("preserve", encoding="utf-8")

    def fake_scholarquest(data_dir, *, variant, download):
        calls.append(("scholarquest", data_dir, variant, download))
        return ScholarQuestDataset(
            name="scholarquest",
            variant=variant,
            source_url="https://example.test/scholarquest",
            queries=(
                ScholarQuestQuery(
                    query_id="sq-1",
                    query="find an arXiv paper",
                    category="topic",
                    gold_arxiv_ids=("2401.00001",),
                    metadata={},
                ),
            ),
            file_path=data_dir / "ScholarQuest-100.jsonl",
        )

    def fake_paper_finding(data_dir, *, split, download):
        calls.append(("paper-finding", data_dir, split, download))
        return PaperFindingDataset(
            name="paper-finding-bench",
            split=split,
            source_url="https://example.test/paper-finding",
            queries=(
                PaperFindingQuery(
                    query_id="metadata_1",
                    query="find a known set",
                    category="metadata",
                    scorer_criteria={"corpus_ids": ["123"]},
                ),
            ),
            file_path=data_dir / "paper-finding.json",
        )

    monkeypatch.setattr("src.benchmark.runner.load_scholar_quest", fake_scholarquest)
    monkeypatch.setattr("src.benchmark.runner.load_paper_finding_bench", fake_paper_finding)
    monkeypatch.setattr(
        "src.benchmark.runner.fetch_arxiv_metadata",
        lambda ids, path, *, download: {i: PaperMetadata("arXiv title", "arXiv abstract") for i in ids},
    )
    monkeypatch.setattr(
        "src.benchmark.runner.fetch_semantic_scholar_metadata",
        lambda ids, path, *, download: {i: PaperMetadata("S2 title", None) for i in ids},
    )

    result = run_benchmark_pipeline(
        tmp_path,
        scholarquest_variant="scholarquest-100",
        split="validation",
        download=False,
    )

    payload = json.loads(result.processed_file.read_text(encoding="utf-8"))
    assert [dataset.name for dataset in result.datasets] == [
        "scholarquest",
        "paper-finding-bench",
    ]
    assert result.record_count == 2
    assert payload["record_count"] == 2
    assert [record["query_id"] for record in payload["records"]] == ["sq-1", "metadata_1"]
    assert payload["records"][0]["source"] == "arxiv"
    assert payload["records"][0]["gold_ids"] == ["2401.00001"]
    assert payload["processing"]["scholarquest_gold_id_limit"] == 10
    assert payload["records"][0]["gold_papers"] == [
        {"id": "2401.00001", "title": "arXiv title", "abstract": "arXiv abstract"}
    ]
    assert payload["records"][1]["gold_papers"][0]["title"] == "S2 title"
    assert result.missing_metadata_count == 0
    assert raw_cache_file.read_text(encoding="utf-8") == "preserve"
    assert calls == [
        ("scholarquest", tmp_path / "ScholarQuest", "scholarquest-100", False),
        ("paper-finding", tmp_path / "asta-bench", "validation", False),
    ]
