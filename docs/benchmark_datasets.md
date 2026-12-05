# Paper-search benchmark datasets

The evaluation pipeline currently uses two datasets:

| Dataset | Source | Gold ID namespace |
| --- | --- | --- |
| ScholarQuest | Public GitHub JSONL files | arXiv IDs |
| PaperFindingBench | AstaBench Hugging Face dataset repository | Semantic Scholar Corpus IDs |

Both are serialized with the same JSON record schema. The `source` field
declares the ID namespace; IDs are not converted between namespaces. The
evaluation code must compare predictions with `gold_ids` using the record's
`source`.

Raw datasets are cached under `benchmarks/`. The runner preserves those files
and writes normalized JSON under a unique
`benchmarks/processed/normalized-<run-id>/` directory.

## Access setup

ScholarQuest is public. PaperFindingBench is loaded from the gated
`allenai/asta-bench` dataset repository:

1. Open <https://huggingface.co/datasets/allenai/asta-bench> and accept its
   access conditions.
2. Create a Hugging Face access token with read permission.
3. Set `HF_TOKEN` or `HF_ACCESS_TOKEN` in the shell.

The runner does not call Semantic Scholar or arXiv APIs to convert IDs. The
ScholarQuest dataset already supplies arXiv IDs, which are kept as-is.

## Download and process

From the repository root, run:

```bash
uv run python -m src.benchmark.runner
```

By default this downloads ScholarQuest-100 and the PaperFindingBench validation
split and saves one normalized JSON file. To choose another ScholarQuest
variant and the AstaBench test split:

```bash
uv run python -m src.benchmark.runner \
  --scholarquest-variant scholarquest \
  --split test
```

Each ScholarQuest query is limited to at most 10 gold papers. When it has more
than 10, the processor selects a deterministic pseudorandom sample using seed
`42`; reruns therefore select the same IDs. The selected IDs receive equal
weights that sum to 1.

Use `--data-dir PATH` to change the raw-data cache root. Use `--output-dir PATH`
to change the output root. Use `--no-download` to require cached dataset files
and prevent network downloads. The runner does not delete raw downloads or
previous normalized runs.

## Normalized evaluation JSON

Every item in `records` has the same keys:

```json
{
  "benchmark": "scholarquest",
  "split": "scholarquest-100",
  "query_id": "BQ_000001",
  "query": "Which papers study ...?",
  "gold_ids": ["2401.00001"],
  "gold_id_weights": [
    {"gold_id": "2401.00001", "weight": 1.0}
  ],
  "source": "arxiv",
  "task_type": "paper_retrieval",
  "gold_ids_complete": true,
  "category": "setting_anchor",
  "scorer_criteria": null,
  "source_url": "https://...",
  "metadata": {}
}
```

For ScholarQuest, `gold_ids` remain arXiv IDs and `source` is `arxiv`.
`gold_id_weights` contains equal per-paper weights. If the processor caps a
larger source gold set at 10, `gold_ids_complete` is `false`.

For PaperFindingBench, `gold_ids` are numeric Semantic Scholar Corpus IDs and
`source` is `semantic_scholar_corpus_id`. Its official `scorer_criteria` are
preserved unchanged; semantic `known_to_be_good` labels are partial and marked
incomplete. `gold_id_weights` is `null` because the benchmark's relevance
criterion weights are not per-paper ID weights.

## Provider references

- [arXiv identifiers and API](./API_providers/arXiv.md)
- [Semantic Scholar identifiers and API](./API_providers/SemanticScholar.md)
- [AstaBench PaperFindingBench description](../asta_repo/asta-bench/astabench/evals/paper_finder/README.md)
- [ScholarQuest dataset files](https://github.com/pty12345/ScholarQuest/tree/main/datasets)
