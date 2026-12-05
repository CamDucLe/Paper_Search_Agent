import pytest

from src.tools.paper_search import (
    _parse_arxiv_feed,
    _parse_semantic_scholar_rows,
)


def test_arxiv_parser_normalizes_ids_and_text():
    payload = b"""<feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <id>http://arxiv.org/abs/2401.00001v3</id>
        <title>A title
          over lines</title>
        <summary>An abstract
          over lines.</summary>
        <published>2024-01-01T00:00:00Z</published>
        <author><name>Ada  Lovelace</name></author>
        <author><name>Alan Turing</name></author>
      </entry>
    </feed>"""

    papers = _parse_arxiv_feed(payload)

    assert papers[0].paper_id == "2401.00001"
    assert papers[0].title == "A title over lines"
    assert papers[0].abstract == "An abstract over lines."
    assert papers[0].year == 2024
    assert papers[0].authors == ("Ada Lovelace", "Alan Turing")


def test_semantic_scholar_parser_keeps_numeric_corpus_ids():
    papers = _parse_semantic_scholar_rows(
        [
            {
                "corpusId": 212718077,
                "title": "Routing Transformers",
                "abstract": "Sparse attention.",
                "year": 2021,
                "url": "https://example.test/paper",
                "externalIds": {"ArXiv": "2103.03230v2"},
                "authors": [{"authorId": "1", "name": "Aurko Roy"}, {"name": None}],
            },
            {"corpusId": "hash-id", "title": "Invalid"},
        ]
    )

    assert len(papers) == 1
    assert papers[0].paper_id == "212718077"
    assert papers[0].source == "semantic_scholar"
    assert papers[0].deduplication_key == "arxiv:2103.03230"
    assert papers[0].authors == ("Aurko Roy",)


def test_arxiv_and_semantic_scholar_versions_share_a_deduplication_key():
    from src.agent.models import Paper

    arxiv = Paper(
        paper_id="2103.03230",
        title="Paper",
        abstract="",
        year=2021,
        source="arxiv",
        aliases=("arxiv:2103.03230",),
    )
    semantic_scholar = Paper(
        paper_id="212718077",
        title="Paper",
        abstract="",
        year=2021,
        source="semantic_scholar",
        aliases=("arxiv:2103.03230",),
    )

    assert arxiv.deduplication_key == semantic_scholar.deduplication_key


def test_parsers_reject_malformed_provider_payloads():
    with pytest.raises(ValueError, match="Invalid XML"):
        _parse_arxiv_feed(b"<broken")
    with pytest.raises(ValueError, match="invalid paper row"):
        _parse_semantic_scholar_rows(["not-an-object"])


def test_rate_limit_helper_is_validated():
    from src.tools.rate_limit import RequestLimiter

    with pytest.raises(ValueError, match="non-negative"):
        RequestLimiter(-1)

