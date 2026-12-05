from __future__ import annotations

import hashlib
import json
import tempfile
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path

from src.benchmark.paper_finding_bench import PaperFindingDataset
from src.benchmark.paper_metadata import PaperMetadata
from src.benchmark.scholar_quest import ScholarQuestDataset

SCHOLARQUEST_MAX_GOLD_IDS = 10
SCHOLARQUEST_SAMPLING_SEED = 42


@dataclass(frozen=True)
class GoldIdWeight:
    """A normalized relevance weight for one gold paper ID."""

    gold_id: str
    weight: float


@dataclass(frozen=True)
class GoldPaper:
    """A gold paper with the provider's title and abstract; None when unavailable."""

    id: str
    title: str | None
    abstract: str | None


@dataclass(frozen=True)
class EvaluationRecord:
    """One normalized benchmark item for retrieval evaluation."""

    benchmark: str
    split: str
    query_id: str
    query: str
    gold_ids: list[str]
    gold_id_weights: list[GoldIdWeight] | None
    source: str
    task_type: str
    gold_ids_complete: bool | None
    category: str | None
    scorer_criteria: dict[str, object] | None
    source_url: str
    metadata: dict[str, object]
    gold_papers: list[GoldPaper] = field(default_factory=list)


def collect_gold_ids_by_source(records: Sequence[EvaluationRecord]) -> dict[str, list[str]]:
    """Group the unique gold IDs of all records by their ID namespace."""
    grouped: dict[str, dict[str, None]] = {}
    for record in records:
        bucket = grouped.setdefault(record.source, {})
        bucket.update(dict.fromkeys(record.gold_ids))
    return {source: list(ids) for source, ids in grouped.items()}


def attach_gold_paper_metadata(
    records: Sequence[EvaluationRecord],
    metadata_by_source: Mapping[str, Mapping[str, PaperMetadata | None]],
) -> list[EvaluationRecord]:
    """Add title and abstract for every gold ID, keeping missing values as None."""
    attached = []
    for record in records:
        metadata = metadata_by_source.get(record.source)
        if metadata is None and record.gold_ids:
            raise ValueError(f"No paper metadata was provided for source {record.source!r}.")
        papers = []
        for gold_id in record.gold_ids:
            if gold_id not in metadata:
                raise ValueError(f"Missing paper metadata for {record.source}:{gold_id}.")
            paper = metadata[gold_id]
            papers.append(
                GoldPaper(
                    id=gold_id,
                    title=paper.title if paper else None,
                    abstract=paper.abstract if paper else None,
                )
            )
        attached.append(replace(record, gold_papers=papers))
    return attached


def select_scholarquest_gold_ids(
    dataset: ScholarQuestDataset,
    *,
    limit: int = SCHOLARQUEST_MAX_GOLD_IDS,
    seed: int = SCHOLARQUEST_SAMPLING_SEED,
) -> dict[str, tuple[str, ...]]:
    """Select a stable pseudorandom subset of at most ``limit`` IDs per query."""
    if limit <= 0:
        raise ValueError("The gold ID limit must be positive.")

    selected_by_query: dict[str, tuple[str, ...]] = {}
    for query in dataset.queries:
        source_ids = tuple(dict.fromkeys(query.gold_arxiv_ids))
        if not source_ids:
            raise ValueError(f"ScholarQuest query {query.query_id!r} has no gold arXiv IDs.")
        if len(source_ids) <= limit:
            selected_by_query[query.query_id] = source_ids
            continue

        def sample_key(arxiv_id: str) -> bytes:
            value = f"{seed}:{query.query_id}:{arxiv_id}".encode("utf-8")
            return hashlib.sha256(value).digest()

        selected_by_query[query.query_id] = tuple(
            sorted(source_ids, key=sample_key)[:limit]
        )
    return selected_by_query


def build_evaluation_records(
    scholarquest: ScholarQuestDataset,
    paper_finding: PaperFindingDataset,
    selected_arxiv_ids: dict[str, tuple[str, ...]],
) -> list[EvaluationRecord]:
    """Convert both benchmarks into one stable evaluation record schema."""
    records: list[EvaluationRecord] = []
    for query in scholarquest.queries:
        selected_ids = selected_arxiv_ids.get(query.query_id)
        if not selected_ids:
            raise ValueError(f"No sampled gold IDs were provided for {query.query_id!r}.")
        records.append(
            EvaluationRecord(
                benchmark=scholarquest.name,
                split=scholarquest.variant,
                query_id=query.query_id,
                query=query.query,
                gold_ids=list(selected_ids),
                gold_id_weights=_equal_gold_weights(selected_ids),
                source="arxiv",
                task_type="paper_retrieval",
                gold_ids_complete=len(query.gold_arxiv_ids) <= SCHOLARQUEST_MAX_GOLD_IDS,
                category=query.category,
                scorer_criteria=None,
                source_url=scholarquest.source_url,
                metadata={
                    **query.metadata,
                    "source_gold_count": len(query.gold_arxiv_ids),
                    "sampling_seed": SCHOLARQUEST_SAMPLING_SEED,
                    "gold_id_limit": SCHOLARQUEST_MAX_GOLD_IDS,
                },
            )
        )

    records.extend(_paper_finding_records(paper_finding))
    return records


def _paper_finding_records(dataset: PaperFindingDataset) -> list[EvaluationRecord]:
    records = []
    for query in dataset.queries:
        criteria = query.scorer_criteria
        if "corpus_ids" in criteria:
            gold_ids = _string_ids(criteria["corpus_ids"], query.query_id)
            gold_ids_complete = True
        elif "known_to_be_good" in criteria:
            gold_ids = _string_ids(criteria["known_to_be_good"], query.query_id)
            gold_ids_complete = False
        else:
            raise ValueError(
                f"PaperFindingBench query {query.query_id!r} has no supported gold IDs."
            )
        records.append(
            EvaluationRecord(
                benchmark=dataset.name,
                split=dataset.split,
                query_id=query.query_id,
                query=query.query,
                gold_ids=gold_ids,
                gold_id_weights=None,
                source="semantic_scholar_corpus_id",
                task_type="paper_retrieval",
                gold_ids_complete=gold_ids_complete,
                category=query.category,
                scorer_criteria=criteria,
                source_url=dataset.source_url,
                metadata={},
            )
        )
    return records


def save_evaluation_dataset(
    records: Sequence[EvaluationRecord],
    dataset_summaries: Sequence[dict[str, object]],
    output_dir: Path,
    *,
    processing_metadata: dict[str, object] | None = None,
) -> Path:
    """Write a versioned JSON evaluation dataset in a unique run directory."""
    if not records:
        raise ValueError("Cannot write an evaluation dataset with no records.")

    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    run_dir = Path(output_dir) / f"normalized-{run_id}"
    run_dir.mkdir(parents=True, exist_ok=False)
    output_path = run_dir / "evaluation_dataset.json"
    payload = {
        "schema_version": 1,
        "created_at": datetime.now(UTC).isoformat(),
        "processing": processing_metadata or {},
        "datasets": list(dataset_summaries),
        "record_count": len(records),
        "records": [asdict(record) for record in records],
    }

    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=run_dir,
        delete=False,
        prefix="evaluation-",
        suffix=".tmp",
    ) as temporary_file:
        json.dump(payload, temporary_file, ensure_ascii=False, indent=2, allow_nan=False)
        temporary_file.write("\n")
        temporary_path = Path(temporary_file.name)
    temporary_path.replace(output_path)
    return output_path


def _equal_gold_weights(gold_ids: Sequence[str]) -> list[GoldIdWeight]:
    if not gold_ids:
        raise ValueError("Cannot assign weights to an empty gold ID list.")
    weight = 1.0 / len(gold_ids)
    return [GoldIdWeight(gold_id=gold_id, weight=weight) for gold_id in gold_ids]


def _string_ids(value: object, query_id: str) -> list[str]:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"Invalid gold ID list for query {query_id!r}.")

    unique_ids: list[str] = []
    seen: set[str] = set()
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"Invalid gold ID list for query {query_id!r}.")
        if item not in seen:
            unique_ids.append(item)
            seen.add(item)
    return unique_ids
