# Paper Search Agent

An agent that finds research papers from a plain-language description, built with
Gemini and LangGraph, plus the tooling to evaluate it. The trial report is `report_PaperSearch.pdf`.

Note: This README file is written manually by me.

Demo video link: https://drive.google.com/file/d/1bNIT0mNTrhil4D5rJt760A7Cl_60O5p3/view?usp=sharing

## Quick start

```bash
uv sync
cp .env.example .env        # then set API KEYS/TOKENS (see .env.example)

# Test what implemented graph return (in the console/terminal)
sh scripts/run_agent.sh "papers on efficient sparse attention in Transformers"

# Start application and do your searching
sh scripts/start_app.sh        # web UI at http://127.0.0.1:8000
```


## Folder Structure

| Path | Contents |
| --- | --- |
| `docs/` | everything about the code base, my task research process, some insights and summary |
| `src/agent/` | LangGraph agent, evidence verification, data models, CLI |
| `src/tools/` | arXiv and Semantic Scholar adapters, shared rate limiter |
| `src/app/` | FastAPI server and single-page web UI |
| `src/benchmark/` | dataset download and normalization (from ScholarQuest and PaperFinderBench)|
| `src/evaluation/` | metrics, matching, runner, baseline, comparison |
| `scripts/` | bash command to run |

Checks: `uv run ruff check src tests && uv run pytest` (tests use fake models and providers; they make no network or paid calls).


## How it works

`plan -> retrieve -> assess -> decide`, looped up to 3 times (Standard = 1 loop,
Deep = 3):

1. **plan**: Gemini-3.5-flash-lite extracts relevance criteria and up to 5 rewritten queries.
2. **retrieve**: Each query goes to arXiv (and Semantic Scholar if enabled), results are merged and deduplicated, later loops add citation expansion.
3. **assess**: Gemini grades each new paper 0 (not relevant) / 1 (relevant) / 2 (highly relevant) from its title and abstract.
4. **decide**: stop at the target count or loop limit, otherwise Gemini checks
   coverage and proposes new queries.

`--evidence-mode audit|enforce` makes the judge cite a verbatim quote per
criterion and checks the quote against the abstract in code (`enforce` also drops
papers with no verified quote). Details: [`docs/agent_service.md`](docs/agent_service.md).

## Evaluate

- Data: `uv run python -m src.benchmark.runner` builds a normalized ScholarQuest + PaperFindingBench file under `benchmarks/processed/`

```bash
scripts/run_eval.sh                                   # 1 random ScholarQuest query
scripts/run_eval.sh --query-limit 25 --seed 0         # more queries; --full for all
scripts/run_ablation.sh 20 0                          # all arms + paired comparison
uv run python -m src.evaluation.compare RUN_DIR_A RUN_DIR_B   # compare any runs
```

Each run writes `results/evaluations/<run>/summary.json` and `results.jsonl`.

## Limitations
- Need to spend more effort on evaluation including metrics, how to evaluate, settings, etc.
- Maybe over simplification.
