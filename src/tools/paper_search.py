from __future__ import annotations

import json
import os
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from typing import Protocol
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from src.agent.models import Paper
from src.benchmark.scholar_quest import normalize_arxiv_id
from src.tools.rate_limit import RequestLimiter

ARXIV_API_URL = "https://export.arxiv.org/api/query"
SEMANTIC_SCHOLAR_API_URL = "https://api.semanticscholar.org/graph/v1"
_ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}


class PaperSearchTool(Protocol):
    source: str

    def search(self, query: str, limit: int) -> list[Paper]: ...

    def related(self, paper: Paper, limit: int) -> list[Paper]: ...


class ArxivSearchTool:
    """Bounded arXiv search with normalized paper metadata."""

    source = "arxiv"

    def __init__(
        self,
        *,
        limiter: RequestLimiter | None = None,
        timeout_seconds: float = 30.0,
    ) -> None:
        self._limiter = limiter or RequestLimiter()
        self._timeout_seconds = timeout_seconds

    def search(self, query: str, limit: int) -> list[Paper]:
        if not query.strip():
            raise ValueError("arXiv search query must not be empty.")
        if limit <= 0:
            raise ValueError("Search limit must be positive.")
        params = urlencode(
            {
                "search_query": f"all:{query}",
                "start": 0,
                "max_results": min(limit, 50),
                "sortBy": "relevance",
            }
        )
        payload = self._request(f"{ARXIV_API_URL}?{params}")
        return _parse_arxiv_feed(payload)

    def related(self, paper: Paper, limit: int) -> list[Paper]:
        del paper, limit
        return []

    def _request(self, url: str) -> bytes:
        self._limiter.wait()
        request = Request(
            url,
            headers={"User-Agent": "PaperSearchAgent/0.1 paper-finder"},
        )
        try:
            with urlopen(request, timeout=self._timeout_seconds) as response:
                return response.read()
        except (HTTPError, URLError) as error:
            raise RuntimeError(f"arXiv search failed: {error}") from error


class SemanticScholarSearchTool:
    """Semantic Scholar keyword and citation search adapter."""

    source = "semantic_scholar"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        limiter: RequestLimiter | None = None,
        timeout_seconds: float = 30.0,
    ) -> None:
        self._api_key = api_key or os.getenv("SEMANTIC_SCHOLAR_TOKEN")
        self._limiter = limiter or RequestLimiter()
        self._timeout_seconds = timeout_seconds

    def search(self, query: str, limit: int) -> list[Paper]:
        if not query.strip():
            raise ValueError("Semantic Scholar search query must not be empty.")
        if limit <= 0:
            raise ValueError("Search limit must be positive.")
        params = urlencode(
            {
                "query": query,
                "limit": min(limit, 100),
                "fields": "corpusId,title,abstract,year,externalIds,url,authors",
            }
        )
        payload = self._request_json(f"{SEMANTIC_SCHOLAR_API_URL}/paper/search?{params}")
        rows = payload.get("data")
        if not isinstance(rows, list):
            raise ValueError("Semantic Scholar search returned invalid data.")
        return _parse_semantic_scholar_rows(rows)

    def related(self, paper: Paper, limit: int) -> list[Paper]:
        if paper.source != self.source:
            return []
        if not paper.paper_id.isdigit() or limit <= 0:
            return []
        params = urlencode(
            {
                "limit": min(limit, 100),
                "fields": (
                    "citingPaper.corpusId,citingPaper.title,citingPaper.abstract,"
                    "citingPaper.year,citingPaper.externalIds,citingPaper.url,citingPaper.authors"
                ),
            }
        )
        payload = self._request_json(
            f"{SEMANTIC_SCHOLAR_API_URL}/paper/CorpusId:{paper.paper_id}/citations?{params}"
        )
        rows = payload.get("data")
        if not isinstance(rows, list):
            raise ValueError("Semantic Scholar citation search returned invalid data.")
        papers = []
        for row in rows:
            if isinstance(row, dict) and isinstance(row.get("citingPaper"), dict):
                papers.extend(_parse_semantic_scholar_rows([row["citingPaper"]]))
        return papers

    def _request_json(self, url: str) -> dict[str, object]:
        self._limiter.wait()
        headers = {
            "User-Agent": "PaperSearchAgent/0.1",
            "Accept": "application/json",
        }
        if self._api_key:
            headers["x-api-key"] = self._api_key
        request = Request(url, headers=headers)
        try:
            with urlopen(request, timeout=self._timeout_seconds) as response:
                payload: object = json.loads(response.read().decode("utf-8"))
        except HTTPError as error:
            retry_after = error.headers.get("Retry-After") if error.headers else None
            suffix = f" Retry-After={retry_after}." if retry_after else ""
            raise RuntimeError(
                f"Semantic Scholar request failed with HTTP {error.code}.{suffix}"
            ) from error
        except (URLError, json.JSONDecodeError) as error:
            raise RuntimeError(f"Semantic Scholar request failed: {error}") from error
        if not isinstance(payload, dict):
            raise ValueError("Semantic Scholar returned a non-object response.")
        return payload


def _parse_arxiv_feed(payload: bytes) -> list[Paper]:
    try:
        root = ET.fromstring(payload)
    except ET.ParseError as error:
        raise ValueError(f"Invalid XML returned by arXiv: {error}") from error
    papers = []
    for entry in root.findall("atom:entry", _ATOM_NS):
        id_node = entry.find("atom:id", _ATOM_NS)
        title_node = entry.find("atom:title", _ATOM_NS)
        if id_node is None or not id_node.text or title_node is None:
            continue
        abstract_node = entry.find("atom:summary", _ATOM_NS)
        authors = tuple(
            name
            for node in entry.findall("atom:author/atom:name", _ATOM_NS)
            if (name := _clean_text(node.text))
        )
        published = entry.find("atom:published", _ATOM_NS)
        year = None
        if published is not None and published.text and published.text[:4].isdigit():
            year = int(published.text[:4])
        papers.append(
            Paper(
                paper_id=normalize_arxiv_id(id_node.text),
                title=_clean_text(title_node.text) or "",
                abstract=_clean_text(abstract_node.text if abstract_node is not None else None)
                or "",
                year=year,
                source="arxiv",
                url=id_node.text,
                aliases=(f"arxiv:{normalize_arxiv_id(id_node.text)}",),
                authors=authors,
            )
        )
    return papers


def _parse_semantic_scholar_rows(rows: Sequence[object]) -> list[Paper]:
    papers = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Semantic Scholar returned an invalid paper row.")
        corpus_id = row.get("corpusId")
        title = row.get("title")
        if corpus_id is None or not isinstance(title, str) or not title.strip():
            continue
        paper_id = str(corpus_id)
        if not paper_id.isdigit():
            continue
        year_value = row.get("year")
        year = year_value if isinstance(year_value, int) else None
        url = row.get("url")
        external_ids = row.get("externalIds")
        aliases = ()
        if isinstance(external_ids, dict):
            arxiv_id = external_ids.get("ArXiv")
            if isinstance(arxiv_id, str) and arxiv_id.strip():
                aliases = (f"arxiv:{normalize_arxiv_id(arxiv_id)}",)
        author_rows = row.get("authors")
        authors = tuple(
            name
            for author in (author_rows if isinstance(author_rows, list) else [])
            if isinstance(author, dict) and (name := _clean_text(author.get("name")))
        )
        papers.append(
            Paper(
                paper_id=paper_id,
                title=_clean_text(title) or title,
                abstract=_clean_text(row.get("abstract")) or "",
                year=year,
                source="semantic_scholar",
                url=url if isinstance(url, str) else None,
                aliases=aliases,
                authors=authors,
            )
        )
    return papers


def _clean_text(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = " ".join(value.split())
    return cleaned or None

