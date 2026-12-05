from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.evaluation.compare import compare, load_arm

LABELS = {
    "baseline": "keyword-baseline",
    "loop1": "paper-finder-1loop",
    "audit": "paper-finder-1loop-audit",
    "loop3": "paper-finder-3loop",
}
METRICS = ("recall", "hit", "precision")


def find_runs(ablation_dir: Path) -> dict[str, Path]:
    """Map arm names to run directories by the agent label stored in each summary."""
    by_label: dict[str, Path] = {}
    for summary_path in sorted(Path(ablation_dir).glob("*/summary.json")):
        label = json.loads(summary_path.read_text(encoding="utf-8"))["agent"].get("label")
        by_label[label] = summary_path.parent
    required = ("baseline", "loop1", "audit")
    missing = [name for name in required if LABELS[name] not in by_label]
    if missing:
        raise FileNotFoundError(f"Missing runs in {ablation_dir}: {', '.join(missing)}")
    return {name: by_label[label] for name, label in LABELS.items() if label in by_label}


def _cell(entry: dict[str, object], metric: str) -> str:
    stat = entry["metrics"][metric]
    low, high = stat["ci95"]
    return f"{stat['mean']:.3f} [{low:.2f}, {high:.2f}]"


def _delta(entry: dict[str, object], metric: str) -> str:
    if not entry["difference"]:
        return "--"
    diff = entry["difference"][metric]
    low, high = diff["ci95"]
    return f"{diff['mean']:+.3f} [{low:+.2f}, {high:+.2f}] ({diff['wins']}/{diff['ties']}/{diff['losses']})"


def _table(report: dict[str, object], labels: list[str], caption: str, tag: str) -> str:
    rows = []
    for entry, label in zip(report["arms"], labels):
        rows.append(
            " & ".join(
                [
                    label,
                    _cell(entry, "recall"),
                    _delta(entry, "recall"),
                    _cell(entry, "hit"),
                    f"{entry['metrics']['precision']['mean']:.3f}",
                    f"{entry['mean_returned']:.1f}",
                    f"{entry['mean_llm_calls']:.1f}",
                    f"{entry['mean_latency_seconds']:.0f}",
                ]
            )
            + r" \\"
        )
    body = "\n".join(rows)
    return (
        "\\begin{table}[h]\n\\scriptsize\\centering\n"
        "\\begin{tabularx}{\\linewidth}{@{}p{0.26\\linewidth}lXlcccc@{}}\n\\toprule\n"
        "Arm & recall [95\\% CI] & $\\Delta$recall vs.\\ first row (W/T/L) & hit [95\\% CI] & "
        "prec.\\,(LB) & returned & LLM calls & s/query \\\\\n\\midrule\n"
        f"{body}\n\\bottomrule\n\\end{{tabularx}}\n"
        f"\\caption{{{caption}}}\n\\label{{tab:{tag}}}\n\\end{{table}}\n"
    )


def write_tables(ablation_dir: Path, out_dir: Path) -> dict[str, object]:
    runs = find_runs(ablation_dir)
    part2_names = [n for n in ("baseline", "loop1", "loop3") if n in runs]
    part2 = compare([load_arm(str(runs[n])) for n in part2_names])
    part3 = compare(
        [
            load_arm(str(runs["loop1"])),
            load_arm(str(runs["audit"])),
            load_arm(f"{runs['audit']}@verified"),
        ]
    )
    count = part2["query_count"]
    note = (
        f"{count} ScholarQuest queries, one run per arm. $\\Delta$ is paired against the "
        "first row; W/T/L = queries where the arm is better/equal/worse. Precision (LB) is a "
        "lower bound because gold is a capped sample."
    )
    (Path(out_dir) / "results_tables_part2.tex").write_text(
        _table(
            part2,
            [
                {"baseline": "Keyword baseline (1 search, top 20)",
                 "loop1": "Agent, 1 loop", "loop3": "Agent, 3 loops"}[n]
                for n in part2_names
            ],
            "Part~2 results. " + note,
            "part2",
        ),
        encoding="utf-8",
    )
    (Path(out_dir) / "results_tables_part3.tex").write_text(
        _table(
            part3,
            [
                "Agent, 1 loop, no quotes",
                "Agent, 1 loop, quotes requested (all returned)",
                "Same run, papers with a verified quote only",
            ],
            "Part~3 results. " + note,
            "part3",
        ),
        encoding="utf-8",
    )
    evidence = json.loads((runs["audit"] / "summary.json").read_text(encoding="utf-8"))["evidence"]
    return {"part2": part2, "part3": part3, "evidence": evidence, "runs": {k: str(v) for k, v in runs.items()}}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write the report's result tables.")
    parser.add_argument("ablation_dir", type=Path)
    parser.add_argument("--out", type=Path, default=Path("docs"))
    args = parser.parse_args(argv)
    print(json.dumps(write_tables(args.ablation_dir, args.out), indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
