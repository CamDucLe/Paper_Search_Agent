# Paper_Search_Agent

## Retrieval benchmark baseline

The evaluation harness supports public retrieval benchmarks from BEIR and
SOTA agentic paper-search benchmarks.

### 1. BEIR SciFact and BEIR SCIDOCS

`beir-scifact` and `beir-scidocs` are downloaded on first run from the official
BEIR archive into `.cache/benchmarks/beir/<dataset>/`; no benchmark data is
committed to the repository. Results are saved per run under
`results/evaluations/` as query-level `results.jsonl` and aggregate
`summary.json`.

Run the deterministic BM25 baseline on five SciFact test queries (a smoke run):

```bash
uv run python -m src.evaluation.cli --benchmark beir-scifact --agent bm25 --query-limit 5
```

Run the full SciFact or SCIDOCS test split:

```bash
uv run python -m src.evaluation.cli --benchmark beir-scifact --agent bm25
uv run python -m src.evaluation.cli --benchmark beir-scidocs --agent bm25
```

Run the project test suite:

```bash
uv run pytest
```

The reported retrieval metrics include precision, recall, F1, and nDCG at
5/10/20/100, MRR, and MAP@100. To compare a Gemini query-rewrite agent with the
BM25 baseline, set `GOOGLE_API_KEY` or `GEMINI_API_KEY` in the environment and
run:

```bash
uv run python -m src.evaluation.cli --agent gemini-bm25
```

The Gemini variant rewrites each query and merges the original-query and
rewrite-based BM25 rankings with reciprocal-rank fusion. It is an initial
retrieval experiment, not yet a full Asta Find Papers replica.

### 2. SOTA agentic benchmarks (`ScholarQuest`, `AutoResearchBench`)

`src/evaluation/sota_benchmarks.py` provides loaders that download and cache:

- **ScholarQuest** (`ScholarQuest-100.jsonl` and `ScholarQuest.jsonl`) into
  `.cache/benchmarks/scholarquest/`
- **AutoResearchBench** (`AutoResearchBench.jsonl.obf.json` -> de-obfuscated
  `AutoResearchBench.jsonl` with SHA-256 verification) into
  `.cache/benchmarks/autoresearchbench/`

Run the deterministic public arXiv API baseline (`arxiv`) or the Gemini
query-rewrite variant (`gemini-arxiv`) on these benchmarks:

```bash
uv run python -m src.evaluation.cli --benchmark scholarquest-100 --agent arxiv --top-k 20 --query-limit 5
uv run python -m src.evaluation.cli --benchmark autoresearchbench --agent arxiv --top-k 20 --query-limit 5
```

Gated HuggingFace benchmarks (`allenai/asta-bench` PaperFindingBench and
`CarlanLark/pasa-dataset` RealScholarQuery) require `HF_ACCESS_TOKEN` with
accepted dataset access on HuggingFace (both currently return HTTP 403 for the
configured token).

SciFact is the first benchmark here because its public corpus, queries, and
fixed qrels support a deterministic end-to-end retrieval baseline. The more
directly task-aligned AstaBench PaperFindingBench is a follow-up adapter: its
metadata/navigational tasks have exact gold sets, while its semantic tasks use
partial labels and estimated recall with LLM relevance judgments. Its scores
therefore require a separate scorer and should not be mixed with BEIR metrics.