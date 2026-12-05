#!/bin/sh
# Evaluate the paper-finder agent on the normalized benchmark data.
# Usage: scripts/run_eval.sh [--query-limit N | --full] [--benchmark scholarquest|paper-finding-bench] ...
# Default is a 1-query trial on ScholarQuest. Run with --help for all options.
# Needs GOOGLE_API_KEY (loaded from .env if present); makes real Gemini and arXiv calls.
set -eu
cd "$(dirname "$0")/.."
if [ -f .env ]; then set -a; . ./.env; set +a; fi
exec uv run python -m src.evaluation.runner "$@"
