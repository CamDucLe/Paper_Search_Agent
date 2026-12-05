import json
from dataclasses import asdict
from pathlib import Path

from src.benchmark.paper_finding_bench import PaperFindingDataset, PaperFindingQuery
from src.benchmark.paper_metadata import PaperMetadata
from src.benchmark.processing import (
    attach_gold_paper_metadata,
    build_evaluation_records,
    collect_gold_ids_by_source,
    save_evaluation_dataset,
    select_scholarquest_gold_ids,
)
from src.benchmark.scholar_quest import ScholarQuestDataset, ScholarQuestQuery


def _scholarquest_dataset(gold_ids: tuple[str, ...]) -> ScholarQuestDataset:
    return ScholarQuestDataset(
        name="scholarquest",
        variant="scholarquest-100",
        source_url="https://example.test/scholarquest",
        queries=(
            ScholarQuestQuery(
                query_id="sq-1",
                query="find papers",
                category="method",
                gold_arxiv_ids=gold_ids,
                metadata={},
            ),
        ),
        file_path=Path("scholarquest.jsonl"),
    )


def _paper_finding_dataset() -> PaperFindingDataset:
    return PaperFindingDataset(
        name="paper-finding-bench",
        split="validation",
        source_url="https://example.test/paper-finding",
        queries=(
            PaperFindingQuery(
                query_id="metadata_1",
                query="find an exact set",
                category="metadata",
                scorer_criteria={"corpus_ids": ["123"]},
            ),
            PaperFindingQuery(
                query_id="semantic_1",
                query="find relevant papers",
                category="semantic",
                scorer_criteria={"known_to_be_good": ["234"], "relevance_criteria": []},
            ),
        ),
        file_path=Path("paper_finding.json"),
    )


def test_scholarquest_sampling_is_stable_and_caps_each_query_at_ten():
    dataset = _scholarquest_dataset(tuple(f"2401.{index:05d}" for index in range(15)))

    first = select_scholarquest_gold_ids(dataset)
    second = select_scholarquest_gold_ids(dataset)

    assert first == second
    assert len(first["sq-1"]) == 10
    assert set(first["sq-1"]).issubset(dataset.queries[0].gold_arxiv_ids)
    assert first["sq-1"] != dataset.queries[0].gold_arxiv_ids[:10]


def test_normalized_records_keep_each_benchmarks_id_namespace():
    scholarquest = _scholarquest_dataset(("2401.00001", "2401.00002"))
    selected = select_scholarquest_gold_ids(scholarquest)

    records = build_evaluation_records(
        scholarquest,
        _paper_finding_dataset(),
        selected,
    )
    serialized = [asdict(record) for record in records]

    assert len({frozenset(record) for record in serialized}) == 1
    assert records[0].gold_ids == ["2401.00001", "2401.00002"]
    assert records[0].source == "arxiv"
    assert [weight.weight for weight in records[0].gold_id_weights] == [0.5, 0.5]
    assert records[0].gold_ids_complete is True
    assert records[1].source == "semantic_scholar_corpus_id"
    assert records[1].gold_ids == ["123"]
    assert records[1].gold_id_weights is None
    assert records[2].gold_ids_complete is False


def test_capped_scholarquest_labels_are_marked_incomplete():
    scholarquest = _scholarquest_dataset(tuple(f"2401.{index:05d}" for index in range(15)))
    records = build_evaluation_records(
        scholarquest,
        _paper_finding_dataset(),
        select_scholarquest_gold_ids(scholarquest),
    )

    assert len(records[0].gold_ids) == 10
    assert records[0].gold_ids_complete is False
    assert sum(weight.weight for weight in records[0].gold_id_weights) == 1.0


def test_saves_uniform_records_to_json(tmp_path):
    scholarquest = _scholarquest_dataset(("2401.00001",))
    records = build_evaluation_records(
        scholarquest,
        _paper_finding_dataset(),
        select_scholarquest_gold_ids(scholarquest),
    )

    output_path = save_evaluation_dataset(records, [], tmp_path / "processed")
    payload = json.loads(output_path.read_text(encoding="utf-8"))

    assert payload["record_count"] == 3
    assert output_path.name == "evaluation_dataset.json"
    assert payload["records"][0]["gold_id_weights"] == [
        {"gold_id": "2401.00001", "weight": 1.0}
    ]


def test_gold_papers_carry_title_and_abstract_and_keep_missing_as_none():
    scholarquest = _scholarquest_dataset(("2401.00001", "2401.00002"))
    records = build_evaluation_records(
        scholarquest, _paper_finding_dataset(), select_scholarquest_gold_ids(scholarquest)
    )

    assert collect_gold_ids_by_source(records) == {
        "arxiv": ["2401.00001", "2401.00002"],
        "semantic_scholar_corpus_id": ["123", "234"],
    }

    attached = attach_gold_paper_metadata(
        records,
        {
            "arxiv": {"2401.00001": PaperMetadata("Title", "Abstract"), "2401.00002": None},
            "semantic_scholar_corpus_id": {
                "123": PaperMetadata("Exact", None),
                "234": PaperMetadata("Partial", "Text"),
            },
        },
    )

    assert [(p.id, p.title, p.abstract) for p in attached[0].gold_papers] == [
        ("2401.00001", "Title", "Abstract"),
        ("2401.00002", None, None),
    ]
    assert attached[1].gold_papers[0].abstract is None
    assert records[0].gold_papers == []
