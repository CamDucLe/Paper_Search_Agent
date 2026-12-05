#!/bin/sh
# Run the paper-finder agent once from the command line.
# Usage: scripts/run_agent.sh "your query" [--target-papers N] [--max-iterations 1|2|3] ...
# Run with --help for all options. Loads .env (GOOGLE_API_KEY, ...) if present.
set -eu
cd "$(dirname "$0")/.."
if [ -f .env ]; then set -a; . ./.env; set +a; fi
exec uv run python -m src.agent.cli "$@"
