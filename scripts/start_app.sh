#!/bin/sh
# Start the Paper Finder web UI (default http://127.0.0.1:8000).
# Usage: scripts/start_app.sh [--host HOST] [--port PORT]
# Loads .env (GOOGLE_API_KEY, ...) if present.
set -eu
cd "$(dirname "$0")/.."
if [ -f .env ]; then set -a; . ./.env; set +a; fi
exec uv run python -m src.app "$@"
