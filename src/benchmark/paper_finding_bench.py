from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.benchmark._common import (
    DEFAULT_BENCHMARK_CACHE,
    download_asta_file,
    read_json_records,
)

_RELEASE = "2025_05"
_DATASET_URL = "https://huggingface.co/datasets/allenai/asta-bench"


@dataclass(frozen=True)
class PaperFindingQuery:
    """One PaperFindingBench query and its benchmark-side scoring criteria."""

    query_id: str
    query: str
    category: str
    scorer_criteria: dict[str, object]


@dataclass(frozen=True)
class PaperFindingDataset:
    """A validation or test split of PaperFindingBench."""

    name: str
    split: str
    source_url: str
    queries: tuple[PaperFindingQuery, ...]
    file_path: Path


def load_paper_finding_bench(
    data_dir: Path = DEFAULT_BENCHMARK_CACHE / "asta-bench",
    split: str = "test",
    *,
    download: bool = True,
    token: str | None = None,
) -> PaperFindingDataset:
    """Load a pinned AstaBench PaperFindingBench split."""
    if split not in {"validation", "test"}:
        raise ValueError("PaperFindingBench split must be 'validation' or 'test'.")

    filename = f"tasks/paper_finder_bench/{split}_{_RELEASE}.json"
    dataset_path = download_asta_file(
        filename,
        Path(data_dir),
        download=download,
        token=token,
    )
    queries: list[PaperFindingQuery] = []
    seen_query_ids: set[str] = set()
    for row_number, row in enumerate(read_json_records(dataset_path), start=1):
        input_data = row.get("input")
        criteria = row.get("scorer_criteria")
        if not isinstance(input_data, dict):
            raise ValueError(f"Expected an 'input' object in {dataset_path}:{row_number}.")
        if not isinstance(criteria, dict):
            raise ValueError(
                f"Expected a 'scorer_criteria' object in {dataset_path}:{row_number}."
            )

        query_id = _required_string(input_data, "query_id", dataset_path, row_number)
        query = _required_string(input_data, "query", dataset_path, row_number)
        if query_id in seen_query_ids:
            raise ValueError(f"Duplicate PaperFindingBench query ID {query_id!r}.")
        seen_query_ids.add(query_id)
        queries.append(
            PaperFindingQuery(
                query_id=query_id,
                query=query,
                category=query_id.split("_", maxsplit=1)[0],
                scorer_criteria=criteria,
            )
        )

    return PaperFindingDataset(
        name="paper-finding-bench",
        split=split,
        source_url=_DATASET_URL,
        queries=tuple(queries),
        file_path=dataset_path,
    )


def _required_string(
    row: dict[str, object], key: str, path: Path, row_number: int
) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Expected non-empty string {key!r} in {path}:{row_number}.")
    return value