import pytest

from src.benchmark import paper_metadata
from src.benchmark.paper_metadata import (
    PaperMetadata,
    _parse_arxiv_feed,
    fetch_arxiv_metadata,
    fetch_semantic_scholar_metadata,
)

ARXIV_FEED = b"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2401.00001v2</id>
    <title>A  Title
      Across Lines</title>
    <summary>  An abstract
      with   spacing. </summary>
  </entry>
  <entry>
    <id>http://arxiv.org/api/errors#incorrect_id_format_for_9999</id>
    <title>Error</title>
    <summary>incorrect id format</summary>
  </entry>
</feed>"""


def test_parses_arxiv_feed_and_ignores_error_entries():
    papers = _parse_arxiv_feed(ARXIV_FEED)

    assert papers == {
        "2401.00001": PaperMetadata(title="A Title Across Lines", abstract="An abstract with spacing.")
    }


def test_arxiv_metadata_marks_unknown_ids_as_none_and_reuses_cache(tmp_path, monkeypatch):
    calls = []

    def fake_urlopen(request, timeout):
        calls.append(request.full_url)

        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return ARXIV_FEED

        return Response()

    monkeypatch.setattr(paper_metadata, "urlopen", fake_urlopen)
    cache_path = tmp_path / "arxiv.json"

    first = fetch_arxiv_metadata(["2401.00001", "9999.99999"], cache_path, pause_seconds=0)
    second = fetch_arxiv_metadata(
        ["2401.00001", "9999.99999"], cache_path, download=False, pause_seconds=0
    )

    assert first == second
    assert first["2401.00001"].title == "A Title Across Lines"
    assert first["9999.99999"] is None
    assert len(calls) == 1
    assert "id_list=2401.00001%2C9999.99999" in calls[0]


def test_semantic_scholar_batches_keep_progress_when_a_later_batch_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(paper_metadata, "SEMANTIC_SCHOLAR_BATCH_SIZE", 2)
    attempts = {"count": 0}

    def fake_fetch(batch):
        attempts["count"] += 1
        if attempts["count"] == 2:
            raise RuntimeError("HTTP 429")
        return {paper_id: PaperMetadata(f"title {paper_id}", None) for paper_id in batch}

    monkeypatch.setattr(paper_metadata, "_fetch_semantic_scholar_batch", fake_fetch)
    cache_path = tmp_path / "s2.json"

    with pytest.raises(RuntimeError, match="429"):
        fetch_semantic_scholar_metadata(["1", "2", "3"], cache_path)

    monkeypatch.setattr(
        paper_metadata,
        "_fetch_semantic_scholar_batch",
        lambda batch: {paper_id: PaperMetadata(f"title {paper_id}", None) for paper_id in batch},
    )
    result = fetch_semantic_scholar_metadata(["1", "2", "3"], cache_path)

    assert [result[i].title for i in ("1", "2", "3")] == ["title 1", "title 2", "title 3"]


def test_no_download_fails_when_metadata_is_not_cached(tmp_path):
    with pytest.raises(FileNotFoundError, match="metadata cache"):
        fetch_arxiv_metadata(["2401.00001"], tmp_path / "arxiv.json", download=False)
