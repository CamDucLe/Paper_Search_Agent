from __future__ import annotations

import argparse
import json
import random
import statistics
import time
import uuid
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from src.evaluation.baselines import BaselineResult, KeywordBaseline
from src.agent.models import AgentResult
from src.evaluation.matching import MatchedPaper, match_papers
from src.evaluation.metrics.retrieval_metrics.set_metrics import (
    DEFAULT_K_VALUES,
    is_coverage_metric,
    result_set_metrics,
)

DEFAULT_DATASET_DIR = Path("benchmarks/processed")
DEFAULT_OUTPUT_DIR = Path("results/evaluations")
BENCHMARKS = ("scholarquest", "paper-finding-bench")
SUPPORTED_SCHEMA_VERSION = 1


class SearchAgent(Protocol):
    def search(self, query: str) -> AgentResult | BaselineResult: ...


@dataclass(frozen=True)
class EvaluationDataset:
    """The normalized evaluation JSON written by ``src.benchmark.runner``."""

    path: Path
    created_at: str
    records: list[dict[str, object]]


@dataclass(frozen=True)
class Selection:
    """Records chosen for a run, and how many candidates were left out."""

    records: list[dict[str, object]]
    available: int
    skipped_no_gold: int


@dataclass(frozen=True)
class QueryResult:
    """One evaluated query with its returned papers and scores."""

    query_id: str
    benchmark: str
    category: str | None
    query: str
    gold_ids: list[str]
    gold_ids_complete: bool | None
    returned: list[dict[str, object]]
    matched_count: int
    metrics: dict[str, float]
    latency_seconds: float
    iterations: int
    stop_reason: str
    trace: list[str]
    llm_calls: int
    provider_calls: int
    evidence_claims: int
    evidence_verified: int
    metrics_verified_only: dict[str, float] | None


def latest_dataset_path(dataset_dir: Path = DEFAULT_DATASET_DIR) -> Path:
    """Return the newest normalized dataset; run directory names sort by timestamp."""
    candidates = sorted(Path(dataset_dir).glob("normalized-*/evaluation_dataset.json"))
    if not candidates:
        raise FileNotFoundError(
            f"No normalized dataset under {dataset_dir}; run `python -m src.benchmark.runner`."
        )
    return candidates[-1]


def load_dataset(path: Path) -> EvaluationDataset:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("schema_version") != SUPPORTED_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported dataset schema {payload.get('schema_version')!r}; "
            f"expected {SUPPORTED_SCHEMA_VERSION}."
        )
    records = payload.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError(f"Dataset has no records: {path}")
    return EvaluationDataset(Path(path), str(payload.get("created_at", "")), records)


def select_records(
    records: Sequence[dict[str, object]],
    benchmark: str,
    *,
    query_limit: int | None,
    seed: int = 0,
) -> Selection:
    """Pick one benchmark's queries that have gold IDs; ``query_limit=None`` means all.

    A limited run draws a seeded random sample so a one-query trial is not always
    the first query of the file, yet the same seed repeats the same queries.
    """
    if query_limit is not None and query_limit <= 0:
        raise ValueError("query_limit must be positive.")
    pool = [record for record in records if record["benchmark"] == benchmark]
    if not pool:
        raise ValueError(f"The dataset has no records for benchmark {benchmark!r}.")
    with_gold = sorted(
        (record for record in pool if record["gold_ids"]),
        key=lambda record: str(record["query_id"]),
    )
    if not with_gold:
        raise ValueError(f"No {benchmark!r} query has gold IDs to evaluate against.")
    skipped_no_gold = len(pool) - len(with_gold)
    if query_limit is not None and query_limit < len(with_gold):
        with_gold = random.Random(seed).sample(with_gold, query_limit)
    return Selection(with_gold, len(pool), skipped_no_gold)


def evaluate_query(
    record: dict[str, object],
    agent: SearchAgent,
    k_values: Sequence[int] = DEFAULT_K_VALUES,
) -> QueryResult:
    """Run the agent on one record's query and score what it returns."""
    gold_ids = list(record["gold_ids"])
    started = time.perf_counter()
    result = agent.search(str(record["query"]))
    latency = time.perf_counter() - started

    gold_titles = {paper["id"]: paper.get("title") for paper in record.get("gold_papers", [])}
    weights = {item["gold_id"]: item["weight"] for item in record["gold_id_weights"] or []}

    def score(items) -> tuple[list[MatchedPaper], dict[str, float]]:
        matched = match_papers(
            str(record["source"]), gold_ids, gold_titles, [item.paper for item in items]
        )
        metrics = result_set_metrics(
            [item.ranking_id for item in matched],
            gold_ids,
            gold_weights=weights or None,
            k_values=k_values,
        )
        return matched, metrics

    matched, metrics = score(result.papers)
    verified_items = [item for item in result.papers if item.verified_criteria]
    return QueryResult(
        query_id=str(record["query_id"]),
        benchmark=str(record["benchmark"]),
        category=record.get("category"),
        query=str(record["query"]),
        gold_ids=gold_ids,
        gold_ids_complete=record.get("gold_ids_complete"),
        returned=[_returned_row(item, paper) for item, paper in zip(matched, result.papers)],
        matched_count=sum(item.matched_gold_id is not None for item in matched),
        metrics=metrics,
        latency_seconds=latency,
        iterations=result.iterations,
        stop_reason=result.stop_reason,
        trace=list(result.evidence),
        llm_calls=result.llm_calls,
        provider_calls=result.provider_calls,
        evidence_claims=result.evidence_claims,
        evidence_verified=result.evidence_verified,
        metrics_verified_only=score(verified_items)[1] if result.evidence_claims else None,
    )


def _returned_row(item: MatchedPaper, judged) -> dict[str, object]:
    return {
        "paper_id": item.paper.paper_id,
        "source": item.paper.source,
        "title": item.paper.title,
        "matched_gold_id": item.matched_gold_id,
        "match_method": item.method,
        "claimed_quotes": len(judged.evidence),
        "verified_quotes": sum(span.verified for span in judged.evidence),
    }


def summarize(results: Sequence[QueryResult]) -> dict[str, object]:
    """Macro-average metrics overall, by category, and on complete-gold queries."""
    if not results:
        raise ValueError("Cannot summarize an empty evaluation.")

    def mean_metrics(rows: Sequence[QueryResult]) -> dict[str, float]:
        return {
            name: statistics.fmean(row.metrics[name] for row in rows)
            for name in rows[0].metrics
        }

    overall = mean_metrics(results)
    complete = [row for row in results if row.gold_ids_complete]
    by_category: dict[str, list[QueryResult]] = {}
    for row in results:
        by_category.setdefault(row.category or "unknown", []).append(row)
    return {
        "coverage_metrics": {k: v for k, v in overall.items() if is_coverage_metric(k)},
        "lower_bound_metrics": {k: v for k, v in overall.items() if not is_coverage_metric(k)},
        "complete_gold_metrics": (
            {"query_count": len(complete), "metrics": mean_metrics(complete)}
            if complete
            else None
        ),
        "by_category": {
            category: {"query_count": len(rows), "metrics": mean_metrics(rows)}
            for category, rows in sorted(by_category.items())
        },
        "cost": {
            "mean_llm_calls": statistics.fmean(row.llm_calls for row in results),
            "mean_provider_calls": statistics.fmean(row.provider_calls for row in results),
        },
        "evidence": _evidence_summary(results),
        "verified_only_metrics": (
            mean_metrics_of([row.metrics_verified_only for row in results])
            if all(row.metrics_verified_only is not None for row in results)
            else None
        ),
        "mean_returned_count": statistics.fmean(len(row.returned) for row in results),
        "mean_matched_count": statistics.fmean(row.matched_count for row in results),
        "mean_latency_seconds": statistics.fmean(row.latency_seconds for row in results),
        "title_matched_papers": sum(
            paper["match_method"] == "title" for row in results for paper in row.returned
        ),
    }


def mean_metrics_of(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    return {name: statistics.fmean(row[name] for row in rows) for name in rows[0]}


def _evidence_summary(results: Sequence[QueryResult]) -> dict[str, object] | None:
    claims = sum(row.evidence_claims for row in results)
    if claims == 0:
        return None
    verified = sum(row.evidence_verified for row in results)
    returned = [paper for row in results for paper in row.returned]
    return {
        "claimed_quotes": claims,
        "verified_quotes": verified,
        "verification_rate": verified / claims,
        "returned_papers": len(returned),
        "returned_papers_with_verified_quote": sum(
            paper["verified_quotes"] > 0 for paper in returned
        ),
    }


def interpretation_notes(benchmark: str) -> list[str]:
    notes = [
        "coverage_metrics (recall) stay unbiased only when gold is a uniform random "
        "sample of the true relevant set; lower_bound_metrics count every unlabelled "
        "returned paper as wrong.",
        "complete_gold_metrics uses only queries whose gold set is complete, where "
        "precision and F1 are not lower bounds.",
    ]
    if benchmark == "scholarquest":
        notes.append(
            "ScholarQuest gold was capped at 10 IDs sampled per query, so most queries "
            "have incomplete gold."
        )
    else:
        notes.append(
            "PaperFindingBench gold is Semantic Scholar Corpus IDs; arXiv results are "
            "matched by normalised title (approximate), and papers absent from arXiv "
            "cannot be found. Semantic known_to_be_good sets are small and partial, so "
            "recall is a known-good recall, not an unbiased estimate. The benchmark's "
            "LLM-judged estimated-recall score is not computed."
        )
    return notes


def run_evaluation(
    dataset: EvaluationDataset,
    selection: Selection,
    agent: SearchAgent,
    *,
    benchmark: str,
    agent_info: dict[str, object],
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    query_limit: int | None,
    seed: int,
    k_values: Sequence[int] = DEFAULT_K_VALUES,
) -> Path:
    """Evaluate every selected record and write a summary into a new run directory.

    Each query is appended to ``results.jsonl`` as soon as it finishes, so a failed
    long run keeps its completed queries. A failure is raised, never skipped.
    """
    split = str(selection.records[0]["split"])
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    label = str(agent_info.get("label", "paper-finder"))
    run_dir = Path(output_dir) / f"{benchmark}-{split}-{label}-{run_id}"
    run_dir.mkdir(parents=True, exist_ok=False)

    results: list[QueryResult] = []
    started = time.perf_counter()
    with (run_dir / "results.jsonl").open("w", encoding="utf-8") as results_file:
        for record in selection.records:
            result = evaluate_query(record, agent, k_values)
            results.append(result)
            results_file.write(json.dumps(asdict(result), ensure_ascii=False) + "\n")
            results_file.flush()

    summary = {
        "benchmark": benchmark,
        "split": split,
        "dataset_path": str(dataset.path),
        "dataset_created_at": dataset.created_at,
        "source_url": selection.records[0]["source_url"],
        "agent": agent_info,
        "generated_at": datetime.now(UTC).isoformat(),
        "run_seconds": time.perf_counter() - started,
        "selection": {
            "query_limit": query_limit,
            "seed": seed,
            "query_count": len(results),
            "available_query_count": selection.available,
            "skipped_without_gold": selection.skipped_no_gold,
            "query_ids": [result.query_id for result in results],
        },
        "k_values": list(k_values),
        **summarize(results),
        "notes": interpretation_notes(benchmark),
    }
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return run_dir


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be an integer") from error
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate the paper-finder agent on the normalized benchmark data."
    )
    parser.add_argument("--dataset", type=Path, help="Normalized JSON (default: newest).")
    parser.add_argument("--benchmark", choices=BENCHMARKS, default="scholarquest")
    size = parser.add_mutually_exclusive_group()
    size.add_argument(
        "--query-limit", type=_positive_int, default=1, help="Queries to evaluate (default: 1)."
    )
    size.add_argument("--full", action="store_true", help="Evaluate every query with gold IDs.")
    parser.add_argument("--seed", type=int, default=0, help="Sampling seed for a limited run.")
    parser.add_argument(
        "--agent",
        choices=("paper-finder", "keyword-baseline"),
        default="paper-finder",
        help="keyword-baseline = one arXiv search with the raw query, no LLM.",
    )
    parser.add_argument(
        "--evidence-mode",
        choices=("off", "audit", "enforce"),
        default="off",
        help="Ask the judge for verbatim quotes and verify them (audit) or require them (enforce).",
    )
    parser.add_argument("--max-iterations", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--target-papers", type=_positive_int, default=20)
    parser.add_argument("--results-per-query", type=_positive_int, default=10)
    parser.add_argument(
        "--providers", choices=("arxiv", "semantic_scholar", "both"), default="arxiv"
    )
    parser.add_argument("--model", default="gemini-3.5-flash-lite")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser


def main(argv: list[str] | None = None) -> int:
    from src.agent.paper_finder import PaperFinderConfig, create_paper_finder

    args = build_parser().parse_args(argv)
    dataset = load_dataset(args.dataset or latest_dataset_path())
    query_limit = None if args.full else args.query_limit
    selection = select_records(
        dataset.records, args.benchmark, query_limit=query_limit, seed=args.seed
    )
    config = PaperFinderConfig(
        target_papers=args.target_papers,
        max_iterations=args.max_iterations,
        results_per_query=args.results_per_query,
        model_name=args.model,
        evidence_mode=args.evidence_mode,
    )
    providers = ("arxiv", "semantic_scholar") if args.providers == "both" else (args.providers,)
    if args.agent == "keyword-baseline":
        from src.tools.paper_search import ArxivSearchTool
        from src.tools.rate_limit import RequestLimiter

        agent = KeywordBaseline(ArxivSearchTool(limiter=RequestLimiter(2.0)), args.target_papers)
        agent_info = {"label": "keyword-baseline", "name": "arxiv-keyword-baseline",
                      "providers": ["arxiv"], "top_k": args.target_papers}
    else:
        agent = create_paper_finder(config=config, providers=providers)
        label = f"paper-finder-{config.max_iterations}loop"
        if config.evidence_mode != "off":
            label += f"-{config.evidence_mode}"
        agent_info = {
            "label": label,
            "name": "paper-finder",
            "model": config.model_name,
            "providers": list(providers),
            "max_iterations": config.max_iterations,
            "target_papers": config.target_papers,
            "results_per_query": config.results_per_query,
            "evidence_mode": config.evidence_mode,
        }
    run_dir = run_evaluation(
        dataset,
        selection,
        agent,
        benchmark=args.benchmark,
        agent_info=agent_info,
        output_dir=args.output_dir,
        query_limit=query_limit,
        seed=args.seed,
    )
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    print(
        json.dumps(
            {
                "run_dir": str(run_dir),
                "query_count": summary["selection"]["query_count"],
                "coverage_metrics": summary["coverage_metrics"],
                "lower_bound_metrics": summary["lower_bound_metrics"],
                "mean_returned_count": summary["mean_returned_count"],
                "mean_latency_seconds": summary["mean_latency_seconds"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
