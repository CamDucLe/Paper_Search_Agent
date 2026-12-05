from __future__ import annotations

import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

from src.benchmark._common import DEFAULT_BENCHMARK_CACHE, read_json_records

SCHOLARQUEST_URLS = {
    "scholarquest-100": (
        "https://raw.githubusercontent.com/pty12345/ScholarQuest/main/datasets/"
        "ScholarQuest-100.jsonl"
    ),
    "scholarquest": (
        "https://raw.githubusercontent.com/pty12345/ScholarQuest/main/datasets/"
        "ScholarQuest.jsonl"
    ),
}
_ARXIV_VERSION_RE = re.compile(r"v\d+$")
_MAX_DOWNLOAD_BYTES = 50_000_000
_DOWNLOAD_TIMEOUT_SECONDS = 60


@dataclass(frozen=True)
class ScholarQuestQuery:
    """A ScholarQuest query and its known relevant arXiv papers."""

    query_id: str
    query: str
    category: str
    gold_arxiv_ids: tuple[str, ...]
    metadata: dict[str, object]


@dataclass(frozen=True)
class ScholarQuestDataset:
    """A loaded ScholarQuest benchmark variant."""

    name: str
    variant: str
    source_url: str
    queries: tuple[ScholarQuestQuery, ...]
    file_path: Path


def normalize_arxiv_id(raw_id: str) -> str:
    """Remove arXiv URL prefixes, PDF suffixes, and version tags."""
    normalized = raw_id.strip()
    for prefix in (
        "https://arxiv.org/abs/",
        "http://arxiv.org/abs/",
        "https://arxiv.org/pdf/",
        "http://arxiv.org/pdf/",
        "arXiv:",
        "arxiv:",
    ):
        if normalized.startswith(prefix):
            normalized = normalized[len(prefix) :]
            break
    normalized = normalized.removesuffix(".pdf").strip()
    return _ARXIV_VERSION_RE.sub("", normalized)


def load_scholar_quest(
    data_dir: Path = DEFAULT_BENCHMARK_CACHE / "ScholarQuest",
    variant: str = "scholarquest-100",
    *,
    download: bool = True,
) -> ScholarQuestDataset:
    """Load ScholarQuest-100 or the full ScholarQuest data, downloading if absent."""
    if variant not in SCHOLARQUEST_URLS:
        supported = ", ".join(sorted(SCHOLARQUEST_URLS))
        raise ValueError(f"Unsupported ScholarQuest variant {variant!r}; expected {supported}.")

    filename = (
        "ScholarQuest-100.jsonl" if variant == "scholarquest-100" else "ScholarQuest.jsonl"
    )
    target_dir = Path(data_dir)
    dataset_path = target_dir / filename
    source_url = SCHOLARQUEST_URLS[variant]
    if not dataset_path.is_file():
        if not download:
            raise FileNotFoundError(f"ScholarQuest file is missing: {dataset_path}")
        target_dir.mkdir(parents=True, exist_ok=True)
        _download_file(source_url, dataset_path)

    queries: list[ScholarQuestQuery] = []
    seen_query_ids: set[str] = set()
    for line_number, row in enumerate(read_json_records(dataset_path), start=1):
        query_id = _required_string(row, "query_id", dataset_path, line_number)
        query = _required_string(row, "final_query", dataset_path, line_number)
        raw_ids = row.get("answer_arxiv_ids")
        if not isinstance(raw_ids, list) or any(
            not isinstance(item, str) or not item.strip() for item in raw_ids
        ):
            raise ValueError(
                f"Expected a list of non-empty arXiv IDs in {dataset_path}:{line_number}."
            )
        if query_id in seen_query_ids:
            raise ValueError(f"Duplicate ScholarQuest query ID {query_id!r}.")
        seen_query_ids.add(query_id)

        gold_ids = tuple(dict.fromkeys(normalize_arxiv_id(item) for item in raw_ids))
        queries.append(
            ScholarQuestQuery(
                query_id=query_id,
                query=query,
                category=str(row.get("category") or "unknown"),
                gold_arxiv_ids=gold_ids,
                metadata={
                    key: value
                    for key, value in row.items()
                    if key not in {"query_id", "final_query", "answer_arxiv_ids", "category"}
                },
            )
        )

    return ScholarQuestDataset(
        name="scholarquest",
        variant=variant,
        source_url=source_url,
        queries=tuple(queries),
        file_path=dataset_path,
    )


def _download_file(url: str, output_path: Path) -> None:
    request = Request(url, headers={"User-Agent": "PaperSearchAgent/0.1 benchmark loader"})
    try:
        with urlopen(request, timeout=_DOWNLOAD_TIMEOUT_SECONDS) as response:
            payload = response.read(_MAX_DOWNLOAD_BYTES + 1)
    except URLError as error:
        raise RuntimeError(f"Could not download ScholarQuest dataset: {error}") from error
    if len(payload) > _MAX_DOWNLOAD_BYTES:
        raise ValueError("ScholarQuest dataset exceeds the download size limit.")

    with tempfile.NamedTemporaryFile(
        dir=output_path.parent, delete=False, prefix="scholarquest-", suffix=".tmp"
    ) as temporary_file:
        temporary_file.write(payload)
        temporary_path = Path(temporary_file.name)
    temporary_path.replace(output_path)


def _required_string(
    row: dict[str, object], key: str, path: Path, line_number: int
) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Expected non-empty string {key!r} in {path}:{line_number}.")
    return value