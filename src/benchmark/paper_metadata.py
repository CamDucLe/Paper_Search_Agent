from __future__ import annotations

import json
import os
import tempfile
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from src.benchmark.scholar_quest import normalize_arxiv_id

ARXIV_API_URL = "https://export.arxiv.org/api/query"
ARXIV_BATCH_SIZE = 100
ARXIV_PAUSE_SECONDS = 3.0
SEMANTIC_SCHOLAR_BATCH_URL = "https://api.semanticscholar.org/graph/v1/paper/batch"
SEMANTIC_SCHOLAR_BATCH_SIZE = 500
REQUEST_TIMEOUT_SECONDS = 30
_ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}

BatchFetcher = Callable[[Sequence[str]], dict[str, "PaperMetadata | None"]]


@dataclass(frozen=True)
class PaperMetadata:
    """Title and abstract of one paper; either may be missing at the provider."""

    title: str | None
    abstract: str | None


def fetch_arxiv_metadata(
    arxiv_ids: Sequence[str],
    cache_path: Path,
    *,
    download: bool = True,
    pause_seconds: float = ARXIV_PAUSE_SECONDS,
) -> dict[str, PaperMetadata | None]:
    """Fetch title/abstract for arXiv IDs through the arXiv API, using a local cache."""
    return _resolve_metadata(
        arxiv_ids,
        cache_path,
        download=download,
        batch_size=ARXIV_BATCH_SIZE,
        fetch_batch=_fetch_arxiv_batch,
        pause_seconds=pause_seconds,
    )


def fetch_semantic_scholar_metadata(
    corpus_ids: Sequence[str],
    cache_path: Path,
    *,
    download: bool = True,
) -> dict[str, PaperMetadata | None]:
    """Fetch title/abstract for Semantic Scholar Corpus IDs, using a local cache."""
    return _resolve_metadata(
        corpus_ids,
        cache_path,
        download=download,
        batch_size=SEMANTIC_SCHOLAR_BATCH_SIZE,
        fetch_batch=_fetch_semantic_scholar_batch,
        pause_seconds=0.0,
    )


def _resolve_metadata(
    ids: Sequence[str],
    cache_path: Path,
    *,
    download: bool,
    batch_size: int,
    fetch_batch: BatchFetcher,
    pause_seconds: float,
) -> dict[str, PaperMetadata | None]:
    unique_ids = list(dict.fromkeys(ids))
    if any(not paper_id.strip() for paper_id in unique_ids):
        raise ValueError("Paper IDs to fetch must be non-empty strings.")

    cache = _read_cache(Path(cache_path))
    pending = [paper_id for paper_id in unique_ids if paper_id not in cache]
    if pending and not download:
        raise FileNotFoundError(
            f"{len(pending)} papers are not in the metadata cache {cache_path}; "
            "rerun without --no-download to fetch them."
        )

    for index, start in enumerate(range(0, len(pending), batch_size)):
        if index and pause_seconds:
            time.sleep(pause_seconds)
        batch = pending[start : start + batch_size]
        cache.update(fetch_batch(batch))
        _write_cache(Path(cache_path), cache)

    return {paper_id: cache[paper_id] for paper_id in unique_ids}


def _fetch_arxiv_batch(arxiv_ids: Sequence[str]) -> dict[str, PaperMetadata | None]:
    query = urlencode({"id_list": ",".join(arxiv_ids), "max_results": len(arxiv_ids)})
    request = Request(
        f"{ARXIV_API_URL}?{query}",
        headers={"User-Agent": "PaperSearchAgent/0.1 benchmark metadata loader"},
    )
    try:
        with urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            payload = response.read()
    except HTTPError as error:
        raise RuntimeError(f"arXiv API request failed with HTTP {error.code}.") from error
    except URLError as error:
        raise RuntimeError(f"arXiv API request failed: {error}") from error

    parsed = _parse_arxiv_feed(payload)
    return {arxiv_id: parsed.get(normalize_arxiv_id(arxiv_id)) for arxiv_id in arxiv_ids}


def _parse_arxiv_feed(payload: bytes) -> dict[str, PaperMetadata]:
    try:
        root = ET.fromstring(payload)
    except ET.ParseError as error:
        raise ValueError(f"Invalid XML returned by the arXiv API: {error}") from error

    papers: dict[str, PaperMetadata] = {}
    for entry in root.findall("atom:entry", _ATOM_NS):
        id_element = entry.find("atom:id", _ATOM_NS)
        title_element = entry.find("atom:title", _ATOM_NS)
        if id_element is None or not id_element.text or title_element is None:
            continue
        if "/api/errors" in id_element.text:
            continue
        summary_element = entry.find("atom:summary", _ATOM_NS)
        papers[normalize_arxiv_id(id_element.text)] = PaperMetadata(
            title=_clean_text(title_element.text),
            abstract=_clean_text(summary_element.text if summary_element is not None else None),
        )
    return papers


def _fetch_semantic_scholar_batch(
    corpus_ids: Sequence[str],
) -> dict[str, PaperMetadata | None]:
    headers = {
        "Content-Type": "application/json",
        "User-Agent": "PaperSearchAgent/0.1 benchmark metadata loader",
    }
    api_key = os.getenv("SEMANTIC_SCHOLAR_API_KEY")
    if api_key:
        headers["x-api-key"] = api_key
    request = Request(
        f"{SEMANTIC_SCHOLAR_BATCH_URL}?{urlencode({'fields': 'title,abstract'})}",
        data=json.dumps({"ids": [f"CorpusId:{corpus_id}" for corpus_id in corpus_ids]}).encode(),
        headers=headers,
        method="POST",
    )
    try:
        with urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            rows: object = json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        retry_after = error.headers.get("Retry-After") if error.headers else None
        hint = f"; retry after {retry_after} seconds" if retry_after else ""
        raise RuntimeError(
            f"Semantic Scholar request failed with HTTP {error.code}{hint}. "
            "Set SEMANTIC_SCHOLAR_API_KEY for a higher rate limit. Papers fetched "
            "before this error are cached, so rerunning resumes."
        ) from error
    except URLError as error:
        raise RuntimeError(f"Semantic Scholar request failed: {error}") from error

    if not isinstance(rows, list) or len(rows) != len(corpus_ids):
        raise ValueError("Semantic Scholar returned an unexpected paper batch response.")

    papers: dict[str, PaperMetadata | None] = {}
    for corpus_id, row in zip(corpus_ids, rows, strict=True):
        if row is None:
            papers[corpus_id] = None
        elif isinstance(row, dict):
            papers[corpus_id] = PaperMetadata(
                title=_clean_text(row.get("title")),
                abstract=_clean_text(row.get("abstract")),
            )
        else:
            raise ValueError("Semantic Scholar returned an invalid paper row.")
    return papers


def _clean_text(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = " ".join(value.split())
    return cleaned or None


def _read_cache(cache_path: Path) -> dict[str, PaperMetadata | None]:
    if not cache_path.is_file():
        return {}
    try:
        payload: object = json.loads(cache_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid paper metadata cache: {cache_path}") from error
    papers = payload.get("papers") if isinstance(payload, dict) else None
    if not isinstance(papers, dict):
        raise ValueError(f"Invalid paper metadata cache: {cache_path}")

    cache: dict[str, PaperMetadata | None] = {}
    for paper_id, entry in papers.items():
        if entry is None:
            cache[paper_id] = None
        elif isinstance(entry, dict):
            cache[paper_id] = PaperMetadata(
                title=entry.get("title"), abstract=entry.get("abstract")
            )
        else:
            raise ValueError(f"Invalid entry for {paper_id!r} in {cache_path}.")
    return cache


def _write_cache(cache_path: Path, cache: dict[str, PaperMetadata | None]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "papers": {
            paper_id: None if entry is None else {"title": entry.title, "abstract": entry.abstract}
            for paper_id, entry in sorted(cache.items())
        },
    }
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=cache_path.parent,
        delete=False,
        prefix="metadata-",
        suffix=".tmp",
    ) as temporary_file:
        json.dump(payload, temporary_file, ensure_ascii=False, indent=2, allow_nan=False)
        temporary_file.write("\n")
        temporary_path = Path(temporary_file.name)
    temporary_path.replace(cache_path)
