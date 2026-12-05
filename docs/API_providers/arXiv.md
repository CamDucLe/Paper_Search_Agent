# arXiv identifiers and API

ScholarQuest labels use arXiv identifiers. The benchmark processor retains these IDs as its `gold_ids` and marks their namespace with `source="arxiv"`. It does not need to fetch paper metadata or translate IDs for preprocessing.

- [Official arXiv API documentation](https://info.arxiv.org/help/api/index.html)
- https://info.arxiv.org/help/api/basics.html#python_simple_example
