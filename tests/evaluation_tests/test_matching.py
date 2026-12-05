import pytest

from src.agent.models import Paper
from src.evaluation.matching import match_papers, normalize_title


def paper(paper_id, title, source, aliases=()):
    return Paper(
        paper_id=paper_id,
        title=title,
        abstract="",
        year=2024,
        source=source,
        aliases=tuple(aliases),
    )


def test_arxiv_gold_matches_by_id_ignoring_versions_and_across_providers():
    papers = [
        paper("2401.00001", "A", "arxiv", ["arxiv:2401.00001"]),
        paper("555", "B", "semantic_scholar", ["arxiv:2401.00002v3"]),
        paper("777", "C", "semantic_scholar"),
    ]

    matched = match_papers("arxiv", ["2401.00001", "2401.00002"], {}, papers)

    assert [m.matched_gold_id for m in matched] == ["2401.00001", "2401.00002", None]
    assert [m.method for m in matched] == ["id", "id", None]
    assert matched[2].ranking_id == "unmatched:semantic_scholar:777"


def test_corpus_gold_matches_semantic_scholar_by_id_and_arxiv_by_title():
    gold_titles = {"111": "Routing Transformers: Efficient, Sparse Attention!", "222": None}
    papers = [
        paper("111", "Anything", "semantic_scholar"),
        paper("2003.05997", "routing transformers efficient sparse attention", "arxiv"),
        paper("2003.99999", "A different paper", "arxiv"),
    ]

    matched = match_papers("semantic_scholar_corpus_id", ["111", "222"], gold_titles, papers)

    assert [(m.matched_gold_id, m.method) for m in matched] == [
        ("111", "id"),
        ("111", "title"),
        (None, None),
    ]


def test_normalize_title_ignores_case_and_punctuation():
    assert normalize_title("Attention: Is All-You Need?") == "attention is all you need"


def test_unknown_gold_source_is_rejected():
    with pytest.raises(ValueError, match="Unsupported gold ID source"):
        match_papers("doi", ["1"], {}, [])
