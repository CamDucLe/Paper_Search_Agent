from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from src.benchmark._common import DEFAULT_BENCHMARK_CACHE
from src.benchmark.paper_finding_bench import load_paper_finding_bench
from src.benchmark.paper_metadata import fetch_arxiv_metadata, fetch_semantic_scholar_metadata
from src.benchmark.processing import (
    SCHOLARQUEST_MAX_GOLD_IDS,
    SCHOLARQUEST_SAMPLING_SEED,
    attach_gold_paper_metadata,
    build_evaluation_records,
    collect_gold_ids_by_source,
    save_evaluation_dataset,
    select_scholarquest_gold_ids,
)
from src.benchmark.scholar_quest import load_scholar_quest


@dataclass(frozen=True)
class DownloadSummary:
    """Download details for one loaded benchmark dataset."""

    name: str
    selection: str
    record_count: int
    source_url: str
    cache_paths: tuple[str, ...]


@dataclass(frozen=True)
class BenchmarkRunSummary:
    """Summary of a benchmark download and normalized evaluation-data run."""

    datasets: tuple[DownloadSummary, ...]
    record_count: int
    missing_metadata_count: int
    processed_file: Path


def run_benchmark_pipeline(
    data_dir: Path = DEFAULT_BENCHMARK_CACHE,
    *,
    scholarquest_variant: str = "scholarquest-100",
    split: str = "validation",
    download: bool = True,
    output_dir: Path | None = None,
) -> BenchmarkRunSummary:
    """Download, normalize, and save ScholarQuest and PaperFindingBench."""
    root = Path(data_dir)
    scholarquest = load_scholar_quest(
        root / "ScholarQuest",
        variant=scholarquest_variant,
        download=download,
    )
    paper_finding = load_paper_finding_bench(
        root / "asta-bench",
        split=split,
        download=download,
    )
    selected_arxiv_ids = select_scholarquest_gold_ids(scholarquest)
    summaries = (
        DownloadSummary(
            name=scholarquest.name,
            selection=scholarquest.variant,
            record_count=len(scholarquest.queries),
            source_url=scholarquest.source_url,
            cache_paths=(str(scholarquest.file_path),),
        ),
        DownloadSummary(
            name=paper_finding.name,
            selection=paper_finding.split,
            record_count=len(paper_finding.queries),
            source_url=paper_finding.source_url,
            cache_paths=(str(paper_finding.file_path),),
        ),
    )
    records = build_evaluation_records(
        scholarquest,
        paper_finding,
        selected_arxiv_ids,
    )
    gold_ids = collect_gold_ids_by_source(records)
    metadata_dir = root / "paper_metadata"
    metadata_by_source = {
        "arxiv": fetch_arxiv_metadata(
            gold_ids.get("arxiv", []),
            metadata_dir / "arxiv.json",
            download=download,
        ),
        "semantic_scholar_corpus_id": fetch_semantic_scholar_metadata(
            gold_ids.get("semantic_scholar_corpus_id", []),
            metadata_dir / "semantic_scholar.json",
            download=download,
        ),
    }
    records = attach_gold_paper_metadata(records, metadata_by_source)
    missing_metadata_count = sum(
        paper.title is None for record in records for paper in record.gold_papers
    )
    processed_file = save_evaluation_dataset(
        records,
        [asdict(summary) for summary in summaries],
        output_dir or root / "processed",
        processing_metadata={
            "scholarquest_gold_id_limit": SCHOLARQUEST_MAX_GOLD_IDS,
            "scholarquest_sampling_seed": SCHOLARQUEST_SAMPLING_SEED,
            "gold_papers_without_title": missing_metadata_count,
        },
    )
    return BenchmarkRunSummary(
        datasets=summaries,
        record_count=len(records),
        missing_metadata_count=missing_metadata_count,
        processed_file=processed_file,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download, normalize, and save ScholarQuest and PaperFindingBench data."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_BENCHMARK_CACHE,
        help=f"Dataset cache directory (default: {DEFAULT_BENCHMARK_CACHE}).",
    )
    parser.add_argument(
        "--split",
        choices=("validation", "test"),
        default="validation",
        help="PaperFindingBench split to load (default: validation).",
    )
    parser.add_argument(
        "--scholarquest-variant",
        choices=("scholarquest-100", "scholarquest"),
        default="scholarquest-100",
        help="ScholarQuest file to load (default: scholarquest-100).",
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Use cached files only; fail if any required data is missing.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Directory for unique normalized evaluation JSON runs.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary = run_benchmark_pipeline(
        args.data_dir,
        scholarquest_variant=args.scholarquest_variant,
        split=args.split,
        download=not args.no_download,
        output_dir=args.output_dir,
    )
    print(
        json.dumps(
            {
                "data_dir": str(args.data_dir),
                "processed_file": str(summary.processed_file),
                "record_count": summary.record_count,
                "gold_papers_without_title": summary.missing_metadata_count,
                "datasets": [asdict(dataset) for dataset in summary.datasets],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
