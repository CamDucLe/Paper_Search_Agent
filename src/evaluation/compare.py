from __future__ import annotations

import argparse
import json
import random
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

DEFAULT_METRICS = ("recall", "hit", "precision", "mrr")
VERIFIED_SUFFIX = "@verified"


@dataclass(frozen=True)
class Arm:
    """One evaluation run, optionally using its verified-quotes-only scores."""

    label: str
    summary: dict[str, object]
    rows: dict[str, dict[str, object]]
    verified_only: bool

    def values(self, metric: str, query_ids: Sequence[str]) -> list[float]:
        key = "metrics_verified_only" if self.verified_only else "metrics"
        return [float(self.rows[query_id][key][metric]) for query_id in query_ids]


def load_arm(spec: str) -> Arm:
    """Load ``RUN_DIR`` or ``RUN_DIR@verified`` (scores of papers with a verified quote)."""
    verified_only = spec.endswith(VERIFIED_SUFFIX)
    run_dir = Path(spec.removesuffix(VERIFIED_SUFFIX))
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    rows = [
        json.loads(line)
        for line in (run_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]
    if verified_only and any(row["metrics_verified_only"] is None for row in rows):
        raise ValueError(f"{run_dir} has no verified-only scores; run it with --evidence-mode.")
    label = str(summary["agent"].get("label", run_dir.name))
    return Arm(
        label + (" (verified quotes only)" if verified_only else ""),
        summary,
        {row["query_id"]: row for row in rows},
        verified_only,
    )


def bootstrap_ci(
    values: Sequence[float], *, resamples: int = 10_000, seed: int = 0
) -> tuple[float, float, float]:
    """Mean and 95% percentile bootstrap interval over queries."""
    if not values:
        raise ValueError("Cannot bootstrap an empty sample.")
    rng = random.Random(seed)
    n = len(values)
    means = sorted(
        statistics.fmean(rng.choices(values, k=n)) for _ in range(resamples)
    )
    return (
        statistics.fmean(values),
        means[int(0.025 * resamples)],
        means[int(0.975 * resamples) - 1],
    )


def compare(
    arms: Sequence[Arm], metrics: Sequence[str] = DEFAULT_METRICS
) -> dict[str, object]:
    """Per-arm means and paired differences against the first arm, on shared queries."""
    query_sets = [set(arm.rows) for arm in arms]
    if any(ids != query_sets[0] for ids in query_sets):
        raise ValueError("All runs must cover exactly the same queries to be compared.")
    query_ids = sorted(query_sets[0])
    reference = arms[0]
    report: dict[str, object] = {"query_count": len(query_ids), "reference": reference.label}
    report["arms"] = []
    for arm in arms:
        entry: dict[str, object] = {"label": arm.label, "metrics": {}, "difference": {}}
        for metric in metrics:
            values = arm.values(metric, query_ids)
            mean, low, high = bootstrap_ci(values)
            entry["metrics"][metric] = {"mean": mean, "ci95": [low, high]}
            if arm is not reference:
                diffs = [a - b for a, b in zip(values, reference.values(metric, query_ids))]
                d_mean, d_low, d_high = bootstrap_ci(diffs)
                entry["difference"][metric] = {
                    "mean": d_mean,
                    "ci95": [d_low, d_high],
                    "wins": sum(d > 0 for d in diffs),
                    "ties": sum(d == 0 for d in diffs),
                    "losses": sum(d < 0 for d in diffs),
                }
        entry["mean_returned"] = statistics.fmean(
            len(arm.rows[q]["returned"]) for q in query_ids
        )
        entry["mean_latency_seconds"] = statistics.fmean(
            float(arm.rows[q]["latency_seconds"]) for q in query_ids
        )
        entry["mean_llm_calls"] = statistics.fmean(arm.rows[q]["llm_calls"] for q in query_ids)
        report["arms"].append(entry)
    return report


def to_markdown(report: dict[str, object], metrics: Sequence[str] = DEFAULT_METRICS) -> str:
    lines = [
        f"Queries: {report['query_count']}; differences are paired against "
        f"`{report['reference']}`; intervals are 95% bootstrap over queries.",
        "",
        "| Arm | " + " | ".join(metrics) + " | returned | LLM calls | latency s |",
        "| --- |" + " --- |" * (len(metrics) + 3),
    ]
    for entry in report["arms"]:
        cells = [
            f"{entry['metrics'][m]['mean']:.3f} [{entry['metrics'][m]['ci95'][0]:.3f}, "
            f"{entry['metrics'][m]['ci95'][1]:.3f}]"
            for m in metrics
        ]
        lines.append(
            f"| {entry['label']} | " + " | ".join(cells)
            + f" | {entry['mean_returned']:.1f} | {entry['mean_llm_calls']:.1f} "
            f"| {entry['mean_latency_seconds']:.1f} |"
        )
    lines += ["", "Paired difference vs reference (mean [95% CI], wins/ties/losses):", ""]
    for entry in report["arms"][1:]:
        parts = []
        for m in metrics:
            d = entry["difference"][m]
            parts.append(
                f"{m} {d['mean']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}] "
                f"{d['wins']}/{d['ties']}/{d['losses']}"
            )
        lines.append(f"- {entry['label']}: " + "; ".join(parts))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare evaluation runs on shared queries.")
    parser.add_argument("runs", nargs="+", help="Run directories; the first is the reference.")
    parser.add_argument("--metrics", nargs="+", default=list(DEFAULT_METRICS))
    parser.add_argument("--json", action="store_true", help="Print JSON instead of Markdown.")
    args = parser.parse_args(argv)
    if len(args.runs) < 2:
        parser.error("Give at least two runs to compare.")
    report = compare([load_arm(spec) for spec in args.runs], args.metrics)
    print(json.dumps(report, indent=2) if args.json else to_markdown(report, args.metrics))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
