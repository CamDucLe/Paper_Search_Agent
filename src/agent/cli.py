from __future__ import annotations

import argparse
import json
from dataclasses import asdict

from src.agent.paper_finder import PaperFinderConfig, create_paper_finder


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the agentic paper finder.")
    parser.add_argument("query", help="Natural-language scholarly paper request.")
    parser.add_argument("--target-papers", type=int, default=20)
    parser.add_argument("--max-iterations", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--results-per-query", type=int, default=10)
    parser.add_argument("--model", default="gemini-3.5-flash-lite")
    parser.add_argument(
        "--evidence-mode",
        choices=("off", "audit", "enforce"),
        default="off",
        help="Verify quoted evidence (audit) or require it for returned papers (enforce).",
    )
    parser.add_argument(
        "--providers",
        choices=("arxiv", "semantic_scholar", "both"),
        default="arxiv",
        help="Provider set (default: arxiv). Semantic Scholar needs a valid API key.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    agent = create_paper_finder(
        config=PaperFinderConfig(
            target_papers=args.target_papers,
            max_iterations=args.max_iterations,
            results_per_query=args.results_per_query,
            model_name=args.model,
            evidence_mode=args.evidence_mode,
        ),
        providers=(
            ("arxiv", "semantic_scholar")
            if args.providers == "both"
            else (args.providers,)
        ),
    )
    result = agent.search(args.query)
    print(json.dumps(asdict(result), ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

