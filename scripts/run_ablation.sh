#!/bin/sh
# Run every evaluation arm on the same sampled ScholarQuest queries, then compare them.
# Usage: scripts/run_ablation.sh [QUERY_LIMIT] [SEED]      (defaults: 20 0)
# Arms: keyword baseline, agent 1 loop, agent 1 loop + evidence audit, agent 3 loops.
# Makes real Gemini and arXiv calls (about 40 min for 20 queries). Output goes to
# results/ablation-<time>/ including comparison.md.
set -eu
cd "$(dirname "$0")/.."
if [ -f .env ]; then set -a; . ./.env; set +a; fi

LIMIT=${1:-20}
SEED=${2:-0}
OUT="results/ablation-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$OUT"

run_arm() {
  name=$1
  shift
  uv run python -m src.evaluation.runner --query-limit "$LIMIT" --seed "$SEED" \
    --output-dir "$OUT" "$@" > "$OUT/$name.json"
  sed -n 's/.*"run_dir": "\(.*\)",/\1/p' "$OUT/$name.json"
}

BASELINE=$(run_arm baseline --agent keyword-baseline)
LOOP1=$(run_arm loop1 --max-iterations 1)
AUDIT=$(run_arm audit --max-iterations 1 --evidence-mode audit)
LOOP3=$(run_arm loop3 --max-iterations 3)

uv run python -m src.evaluation.compare "$BASELINE" "$LOOP1" "$AUDIT" "$AUDIT@verified" \
  "$LOOP3" | tee "$OUT/comparison.md"
