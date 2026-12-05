from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from src.agent.models import Paper
from src.benchmark.scholar_quest import normalize_arxiv_id

ARXIV_SOURCE = "arxiv"
CORPUS_ID_SOURCE = "semantic_scholar_corpus_id"


@dataclass(frozen=True)
class MatchedPaper:
    """A returned paper and the gold ID it was matched to, if any."""

    paper: Paper
    matched_gold_id: str | None
    method: str | None

    @property
    def ranking_id(self) -> str:
        """Gold ID when matched, otherwise a unique token so it still takes a rank."""
        return self.matched_gold_id or f"unmatched:{self.paper.deduplication_key}"


def normalize_title(title: str) -> str:
    """Case-fold and drop punctuation so provider formatting differences do not matter."""
    return " ".join(re.sub(r"[\W_]+", " ", title.casefold()).split())


def match_papers(
    gold_source: str,
    gold_ids: Sequence[str],
    gold_titles: Mapping[str, str | None],
    papers: Sequence[Paper],
) -> list[MatchedPaper]:
    """Match returned papers, in rank order, against one query's gold papers.

    ``arxiv`` gold matches by arXiv ID. ``semantic_scholar_corpus_id`` gold
    matches Semantic Scholar results by Corpus ID, and arXiv results by exact
    normalised title because the two ID spaces cannot be compared directly; a
    title match is therefore approximate and is reported as ``method="title"``.
    """
    if gold_source == ARXIV_SOURCE:
        gold_by_key = {normalize_arxiv_id(gold_id): gold_id for gold_id in gold_ids}
        return [_match_arxiv(paper, gold_by_key) for paper in papers]
    if gold_source == CORPUS_ID_SOURCE:
        gold_set = set(gold_ids)
        title_to_gold = {
            normalize_title(title): gold_id
            for gold_id in gold_ids
            if (title := gold_titles.get(gold_id))
        }
        return [_match_corpus(paper, gold_set, title_to_gold) for paper in papers]
    raise ValueError(f"Unsupported gold ID source {gold_source!r}.")


def _arxiv_id(paper: Paper) -> str | None:
    for alias in paper.aliases:
        if alias.startswith("arxiv:"):
            return normalize_arxiv_id(alias.removeprefix("arxiv:"))
    if paper.source == "arxiv":
        return normalize_arxiv_id(paper.paper_id)
    return None


def _match_arxiv(paper: Paper, gold_by_key: Mapping[str, str]) -> MatchedPaper:
    arxiv_id = _arxiv_id(paper)
    gold_id = gold_by_key.get(arxiv_id) if arxiv_id else None
    return MatchedPaper(paper, gold_id, "id" if gold_id else None)


def _match_corpus(
    paper: Paper, gold_set: set[str], title_to_gold: Mapping[str, str]
) -> MatchedPaper:
    if paper.source == "semantic_scholar" and paper.paper_id in gold_set:
        return MatchedPaper(paper, paper.paper_id, "id")
    gold_id = title_to_gold.get(normalize_title(paper.title)) if paper.title else None
    return MatchedPaper(paper, gold_id, "title" if gold_id else None)
