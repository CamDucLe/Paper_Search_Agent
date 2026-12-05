# Semantic Scholar Graph API

PaperFindingBench gold labels use Semantic Scholar's numeric `corpusId`. Semantic Scholar's `paperId` is a different, hash-like identifier; do not compare it directly with PaperFindingBench `corpus_ids`.

The current benchmark preprocessing pipeline does not call the Semantic Scholar API. It preserves PaperFindingBench Corpus IDs and ScholarQuest arXiv IDs in their respective namespaces, identified by each record's `source`.

- [Official Graph API documentation](https://api.semanticscholar.org/api-docs/graph)
- [Paper batch endpoint schema](https://api.semanticscholar.org/graph/v1/swagger.json)
