import json

import pytest

from src.benchmark.paper_finding_bench import load_paper_finding_bench


def test_loads_cached_paper_finding_split(tmp_path):
    data_dir = tmp_path / "asta-bench"
    dataset_file = data_dir / "tasks/paper_finder_bench/validation_2025_05.json"
    dataset_file.parent.mkdir(parents=True)
    dataset_file.write_text(
        json.dumps(
            [
                {
                    "input": {"query_id": "semantic_1", "query": "find papers"},
                    "scorer_criteria": {"known_to_be_good": ["123"]},
                }
            ]
        ),
        encoding="utf-8",
    )

    dataset = load_paper_finding_bench(
        data_dir,
        split="validation",
        download=False,
    )

    assert dataset.queries[0].category == "semantic"
    assert dataset.queries[0].query == "find papers"
    assert dataset.queries[0].scorer_criteria == {"known_to_be_good": ["123"]}


def test_rejects_unsupported_paper_finding_split(tmp_path):
    with pytest.raises(ValueError, match="split must be"):
        load_paper_finding_bench(tmp_path, split="dev")
