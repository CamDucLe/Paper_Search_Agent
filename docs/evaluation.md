# Evaluating the paper-finder agent

`src/evaluation/runner.py` runs the agent on the normalized benchmark data made
by `src.benchmark.runner` (see [`benchmark_datasets.md`](./benchmark_datasets.md))
and scores what it returns.

## Run

`scripts/run_eval.sh` loads `.env` and needs `GOOGLE_API_KEY`. Each query makes
real Gemini and arXiv calls (about 18 s per query in a standard 1-loop run).

```bash
scripts/run_eval.sh                          # 1 random ScholarQuest query (trial)
scripts/run_eval.sh --query-limit 10 --seed 3
scripts/run_eval.sh --full                   # every ScholarQuest-100 query (~30 min)
scripts/run_eval.sh --benchmark paper-finding-bench --query-limit 5
scripts/run_eval.sh --max-iterations 3 --target-papers 15 --results-per-query 15
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--benchmark` | `scholarquest` | one benchmark per run; scores are never mixed |
| `--query-limit N` / `--full` | `1` | seeded random sample, or all queries that have gold IDs |
| `--seed` | `0` | the same seed picks the same queries |
| `--max-iterations`, `--target-papers`, `--results-per-query`, `--providers`, `--model` | agent defaults, 1 loop | same meaning as in the agent; recorded in `summary.json` |
| `--dataset` | newest `benchmarks/processed/normalized-*` | normalized JSON to use |

Each run writes a new `results/evaluations/<benchmark>-<split>-paper-finder-<run-id>/`
with:

- `results.jsonl`: one line per query with the returned papers, which gold paper
  each matched, per-query metrics, latency, and the agent trace. It is written as
  each query finishes, so a run that fails keeps its finished queries.
- `summary.json`: dataset, agent settings, selected query IDs, mean metrics, and
  notes. It is written only when every selected query succeeded.

A query that fails (provider or Gemini error) stops the run with that error; it
is never skipped or scored as 0.

## Why the metrics were changed

`ir_metrics.retrieval_metrics` assumes a long ranked list and a complete gold
set. Neither holds here, so `metrics/retrieval_metrics/set_metrics.py` scores the
returned set, and the runner splits the results into two groups.

| Problem | Effect | What the runner does |
| --- | --- | --- |
| The agent returns at most `target_papers` (10-25) papers | `@100` and `precision@k` with a fixed `k` are meaningless | precision, recall, F1 over the returned set; recall/nDCG at k = 5, 10, 20 only |
| ScholarQuest gold is a random sample of at most 10 IDs per query; 82 of 100 queries are incomplete | a correct paper outside the sample counts as wrong | `coverage_metrics` (recall family) are unbiased under random sampling; everything else is reported as `lower_bound_metrics` |
| PaperFindingBench semantic gold is a small partial known-good set | recall is a known-good recall, not full recall | stated in `notes`; only exact-set queries are complete |
| Equal gold weights were added in preprocessing | | `weighted_recall` uses them (equals `recall` when weights are equal) |

- `coverage_metrics`: `recall`, `weighted_recall`, `recall@k`.
- `lower_bound_metrics`: `precision`, `f1`, `hit`, `mrr`, `ndcg@k`. These treat
  every unlabelled returned paper as wrong, so they are underestimates when gold
  is sampled or partial.
- `complete_gold_metrics`: all metrics over only the queries whose gold set is
  complete, where precision and F1 are not lower bounds. It is `null` if no
  selected query has complete gold.

An empty result scores 0 for every metric. Check `mean_returned_count` next to
the scores, because the agent returns only papers it judged highly relevant and
may return fewer than the target.

## How returned papers are matched to gold

- **ScholarQuest** (arXiv gold): exact arXiv ID, ignoring version. A Semantic
  Scholar result also matches when it carries the same arXiv ID.
- **PaperFindingBench** (Corpus-ID gold): Semantic Scholar results match by
  Corpus ID. The default agent only uses arXiv, so arXiv results are matched to
  gold by exact normalized title (case and punctuation ignored). This is
  approximate: a renamed paper is missed, and gold papers that are not on arXiv
  can never be found. `summary.json` counts these as `title_matched_papers`.

The official PaperFindingBench scores (F1 over exact sets, LLM-judged estimated
recall and nDCG) are not computed here.

## Reading a result

A single query says almost nothing; recall on one query is 0 or a few tenths.
In a 5-query trial the mean recall was 0.08 and `hit` was 0.6 (3 of 5 queries
found at least one gold paper), with 7 papers returned per query on average.
That trial shows the pipeline works, not how good the agent is. A baseline
(for example arXiv keyword search without the Gemini judge), a larger sample,
and confidence intervals are needed before comparing with Asta or Google
Scholar.

The summary cannot yet say whether a miss came from retrieval or from the
relevance judge, because the agent returns only the papers it kept. Exposing the
judged candidate pool would let a run report candidate-pool recall separately.
