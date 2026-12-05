import json

import pytest

from src.benchmark.scholar_quest import load_scholar_quest, normalize_arxiv_id


def test_loads_cached_scholarquest_and_normalizes_gold_ids(tmp_path):
    dataset_file = tmp_path / "ScholarQuest-100.jsonl"
    dataset_file.write_text(
        json.dumps(
            {
                "query_id": "q1",
                "final_query": "find a paper",
                "category": "semantic",
                "answer_arxiv_ids": ["https://arxiv.org/abs/2401.00001v2"],
                "source": "fixture",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    dataset = load_scholar_quest(tmp_path, download=False)

    assert dataset.queries[0].query == "find a paper"
    assert dataset.queries[0].gold_arxiv_ids == ("2401.00001",)
    assert dataset.queries[0].metadata == {"source": "fixture"}


def test_rejects_unsupported_scholarquest_variant(tmp_path):
    with pytest.raises(ValueError, match="Unsupported ScholarQuest variant"):
        load_scholar_quest(tmp_path, variant="unknown")


def test_normalize_arxiv_id_strips_pdf_and_version():
    assert normalize_arxiv_id("arXiv:2401.00001v3.pdf") == "2401.00001"
