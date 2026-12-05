# Repository guide

## Project goal and current phase

Build and evaluate a scholarly paper-finding agent, using Ai2 Asta Find Papers
and Google Scholar as reference systems. Work is currently in **Part 2**. The
first Part 2 milestone is a reproducible evaluation harness and baseline; the
current BM25/Gemini experiments are not yet a full Asta-like service.

Use the review documents as the evidence base:

- `docs/review/1_ASTA_FIND_PAPERS_REVIEW.md`: Asta pipeline, benchmark, and
  evidence limitations.
- `docs/review/2_GOOGLE_SCHOLAR_COMPARISON.md`: fair comparison protocol and
  Google Scholar's documented behavior.
- `docs/review/3_SOTA_PaperSearch_AgenticLiteratureSearch.md`: retrieval and
  agentic-search literature, recent systems, and benchmark limitations.

Do not present code-snapshot observations as verified live-product behavior.
Do not claim one system is better without a matched evaluation.

## Repository layout

### Current code

```text
src/
  evaluation/
    dataset.py                         # public BEIR SciFact download and parsing
    agents.py                          # deterministic BM25 baseline
    gemini_agent.py                    # Gemini query rewriting with LangGraph
    runner.py                          # per-query and aggregate evaluation
    cli.py                             # benchmark entry point
    metrics/
      retrieval_metrics/ir_metrics.py  # ranked retrieval metrics
      embedding_based_metrics/         # embedding-based metrics
      llm_based_metrics/               # LLM-judged metrics
  agents/                              # reserved for the Part 2 search service
  core/                                # shared domain models and interfaces
tests/
  evaluation/
    test_dataset.py
    test_metrics.py
    test_agents.py
    test_runner.py
docs/
  review/                              # Part 1 evidence and SOTA reviews
results/
  evaluations/<run-id>/
    summary.json
    results.jsonl
.cache/benchmarks/                     # downloaded datasets; do not commit
```

Keep evaluation baselines in `src/evaluation/`. Put the eventual user-facing
search workflow in `src/agents/`, reusable schemas and domain logic in
`src/core/`, and external provider adapters in a focused `src/tools/` package
when that package is introduced. Do not mix benchmark scoring with production
agent behavior. Keep the existing `embedding_based_metrics` and
`llm_based_metrics` areas for metrics that actually need those methods; do not
add dependencies or abstractions before a concrete use case requires them.

## Part 2 evaluation plan

Evaluation comes before expanding the agent. Preserve the baseline so each
agent change can be measured against it.

1. **Starter benchmark: BEIR SciFact.** It is a public scientific-retrieval
   dataset with a fixed corpus, queries, and qrels. The loader downloads it on
   demand into `.cache/benchmarks/beir/scifact/`; do not commit the dataset.
2. **Starter baseline: BM25.** Keep it deterministic and runnable without an
   API key. It is a lexical baseline, not a substitute for an expert or a claim
   of state-of-the-art quality.
3. **Current Gemini experiment:** `gemini-bm25` rewrites a query with
   `langchain-google-genai`, then combines original and rewritten BM25 rankings
   using reciprocal-rank fusion in LangGraph. It is a controlled query-rewrite
   comparison, not yet the complete paper-finding agent.
4. **Next benchmark adapter: AstaBench PaperFindingBench.** Its navigational
   and metadata tasks have known gold sets; its semantic tasks use partial
   labels, LLM relevance judgements, and estimated recall. Implement it as a
   separate adapter/scorer. Never mix its scores with BEIR scores or treat its
   semantic recall estimate as exact.
5. **Head-to-head evaluation:** compare the agent with Asta Find Papers and
   Google Scholar only under a recorded query set and interaction budget.
   Include single-shot and fixed-budget expert tracks, independent blinded
   relevance judgements, query-level variance, latency, and model/API cost.
   Pool candidates and deduplicate paper versions before judging. Do not use
   either system's own relevance explanations as the gold labels.

The current retrieval metrics are macro-averaged over evaluated queries:
precision, recall, F1, and nDCG at 5/10/20/100, MRR, and MAP@100. Keep metric
definitions explicit, test their edge cases, and record the benchmark, split,
dataset source, agent/model, cutoff, query count, and run time in each summary.
Add task-specific metrics such as hard-constraint pass rate, evidence
faithfulness, or cost only when the corresponding labels or measurements are
available; never fill missing values with success-shaped defaults.

Part 2 design should build on the reviewed evidence: retain lexical retrieval,
add dense retrieval and citation signals as measured channels, use structured
query constraints, rerank a bounded candidate pool, and expose source evidence.
Keep planning, retrieval, judging, filtering, and stopping as separable,
observable steps so each can be evaluated.

## Part 3 research direction

Potential improvements must be checked against the recent literature before
being called novel. WisPaper already uses an evidence-linked checklist, and
PAPER PILOT already supports clarification and editable workflows. A possible
follow-up is independent source-span/entailment verification combined with a
calibrated coverage or stopping estimate, but it is only a hypothesis. Define a
baseline, ablation, and measurable user need before implementation; show whether
it improves relevance or faithfulness without unacceptable latency, cost, or
recall loss.

## Coding rules

- Use Python 3.13 as declared in `pyproject.toml`; manage dependencies and runs
  with `uv`. Do not add a package unless the implementation needs it.
- Follow Ruff's 100-character line limit. Add type annotations to public
  functions, methods, and shared data structures. Prefer simple typed
  interfaces and existing dependencies over unnecessary frameworks or
  abstractions.
- Use `snake_case` for modules, functions, and variables; `PascalCase` for
  classes; and `UPPER_SNAKE_CASE` for constants. Test files use the
  `test_<component>.py` pattern and tests describe observable behavior.
- Keep functions focused and modules organized by responsibility. Preserve
  deterministic ordering and stable paper IDs wherever retrieval results are
  compared or persisted.
- Surface invalid input, network, parsing, and provider errors. Do not use broad
  exception catches, silent fallbacks, hidden retries, or fabricated success
  results. If a provider is unavailable, fail clearly or expose an explicit
  opt-in fallback.
- Never commit API keys, `.env` contents, downloaded benchmark corpora, or other
  secrets. Read credentials only from environment variables such as
  `GOOGLE_API_KEY` or `GEMINI_API_KEY`.
- Keep code comments sparse. Do not narrate obvious operations in inline
  comments. Use short docstrings to describe a module, public class, or public
  function's purpose and contract; use a comment only for a non-obvious
  invariant. Put longer rationale and research decisions in documentation.
- Make surgical changes and preserve unrelated worktree changes. Do not
  overwrite existing evaluation outputs; each run must get a unique directory.

## Test organization and verification

Keep tests small and responsibility-focused rather than accumulating a
monolithic test module. The current split is intentional:

- `test_dataset.py`: parsing, downloads/cache behavior, and malformed data;
- `test_metrics.py`: metric formulas, cutoffs, duplicates, and empty judgements;
- `test_agents.py`: BM25 and Gemini/LangGraph behavior with fake models;
- `test_runner.py`: aggregation, ordering, validation, and persisted output.

As a component grows, split its tests into focused files (for example,
`test_bm25_agent.py` and `test_gemini_agent.py`). Unit tests must not require
network access, a live Gemini key, or paid API calls. Mock the provider/model;
test real public-data downloads only in an explicit integration/smoke run.

Run the project checks from the repository root:

```bash
uv run ruff check src tests
uv run pytest
uv run python -m src.evaluation.cli --agent bm25 --query-limit 5
```

The smoke command downloads SciFact if needed and writes an evaluation run
under `results/evaluations/`. Run the full test split with:

```bash
uv run python -m src.evaluation.cli --agent bm25
```

Run the Gemini experiment only when an API key is configured; it makes external
model calls and may incur cost:

```bash
uv run python -m src.evaluation.cli --agent gemini-bm25
```

After code changes, run the focused tests first, then the documented checks
covering the changed behavior. Inspect generated summary metrics and result
files; a successful process exit alone does not establish retrieval quality.
Report which tests and benchmark split ran, and distinguish a mocked Gemini
test from a live API evaluation.

## Product references

- Asta Find Papers: <https://asta.allen.ai>
- Google Scholar: <https://scholar.google.com>
- BEIR: <https://arxiv.org/abs/2104.08663>
- AstaBench: <https://arxiv.org/abs/2510.21652>
