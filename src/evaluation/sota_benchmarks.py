from __future__ import annotations

import base64
import gzip
import hashlib
import json
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

SCHOLARQUEST_URLS: dict[str, str] = {
    "scholarquest-100": (
        "https://raw.githubusercontent.com/pty12345/ScholarQuest/main/datasets/"
        "ScholarQuest-100.jsonl"
    ),
    "scholarquest": (
        "https://raw.githubusercontent.com/pty12345/ScholarQuest/main/datasets/"
        "ScholarQuest.jsonl"
    ),
}
AUTORESEARCHBENCH_URL = (
    "https://huggingface.co/datasets/Lk123/AutoResearchBench/resolve/main/"
    "AutoResearchBench.jsonl.obf.json"
)
_SCHEME_PUBLIC = "public_canary_xor_sha256"
_MAX_DOWNLOAD_BYTES = 50_000_000
_DOWNLOAD_TIMEOUT_SECONDS = 60
_ARXIV_VERSION_RE = re.compile(r"v\d+$")


@dataclass(frozen=True)
class AgenticBenchmarkQuery:
    """One query and its gold arXiv IDs from an agentic paper-search benchmark."""

    query_id: str
    query: str
    category: str
    gold_arxiv_ids: tuple[str, ...]
    metadata: dict[str, object]


@dataclass(frozen=True)
class AgenticBenchmarkDataset:
    """Collection of queries and arXiv-based ground-truth answers."""

    name: str
    variant: str
    queries: tuple[AgenticBenchmarkQuery, ...]
    source_url: str


def normalize_arxiv_id(raw_id: str) -> str:
    """Normalize an arXiv identifier by stripping URL prefixes and version tags."""
    cleaned = raw_id.strip()
    for prefix in (
        "https://arxiv.org/abs/",
        "http://arxiv.org/abs/",
        "https://arxiv.org/pdf/",
        "http://arxiv.org/pdf/",
        "arXiv:",
        "arxiv:",
    ):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :]
            break
    cleaned = cleaned.removesuffix(".pdf").strip()
    return _ARXIV_VERSION_RE.sub("", cleaned)


def load_scholarquest(
    data_dir: Path,
    variant: str = "scholarquest-100",
    *,
    download: bool = True,
) -> AgenticBenchmarkDataset:
    """Load ScholarQuest or ScholarQuest-100, downloading from GitHub if absent."""
    if variant not in SCHOLARQUEST_URLS:
        supported = ", ".join(sorted(SCHOLARQUEST_URLS))
        raise ValueError(
            f"Unsupported ScholarQuest variant {variant!r}; expected one of: {supported}."
        )

    source_url = SCHOLARQUEST_URLS[variant]
    filename = "ScholarQuest-100.jsonl" if variant == "scholarquest-100" else "ScholarQuest.jsonl"
    target_dir = Path(data_dir)
    jsonl_path = target_dir / filename
    if not jsonl_path.is_file():
        if not download:
            raise FileNotFoundError(f"ScholarQuest file is missing: {jsonl_path}")
        target_dir.mkdir(parents=True, exist_ok=True)
        _download_to_file(source_url, jsonl_path, f"ScholarQuest ({variant})")

    queries: list[AgenticBenchmarkQuery] = []
    for line_number, row in enumerate(_read_jsonl(jsonl_path), start=1):
        query_id = _required_str(row, "query_id", jsonl_path, line_number)
        query = _required_str(row, "final_query", jsonl_path, line_number)
        raw_ids = row.get("answer_arxiv_ids")
        if not isinstance(raw_ids, list) or any(
            not isinstance(item, str) or not item.strip() for item in raw_ids
        ):
            raise ValueError(
                f"Expected a list of non-empty arXiv IDs in {jsonl_path}:{line_number}."
            )
        gold_ids = tuple(dict.fromkeys(normalize_arxiv_id(item) for item in raw_ids))
        category = str(row.get("category") or "unknown")
        metadata = {
            key: value
            for key, value in row.items()
            if key not in {"query_id", "final_query", "answer_arxiv_ids", "category"}
        }
        queries.append(
            AgenticBenchmarkQuery(
                query_id=query_id,
                query=query,
                category=category,
                gold_arxiv_ids=gold_ids,
                metadata=metadata,
            )
        )

    if not queries:
        raise ValueError(f"ScholarQuest dataset is empty: {jsonl_path}")

    return AgenticBenchmarkDataset(
        name="scholarquest",
        variant=variant,
        queries=tuple(queries),
        source_url=source_url,
    )


def load_autoresearchbench(
    data_dir: Path,
    task: str | None = None,
    *,
    download: bool = True,
) -> AgenticBenchmarkDataset:
    """Load AutoResearchBench, downloading and de-obfuscating if absent."""
    if task is not None and task not in {"deep", "wide"}:
        raise ValueError(f"Invalid AutoResearchBench task {task!r}; expected 'deep' or 'wide'.")

    target_dir = Path(data_dir)
    obf_path = target_dir / "AutoResearchBench.jsonl.obf.json"
    jsonl_path = target_dir / "AutoResearchBench.jsonl"

    if not jsonl_path.is_file():
        if not obf_path.is_file():
            if not download:
                raise FileNotFoundError(
                    f"AutoResearchBench files are missing in {target_dir}."
                )
            target_dir.mkdir(parents=True, exist_ok=True)
            _download_to_file(
                AUTORESEARCHBENCH_URL, obf_path, "AutoResearchBench obfuscated bundle"
            )
        _deobfuscate_autoresearchbench(obf_path, jsonl_path)

    queries: list[AgenticBenchmarkQuery] = []
    for line_number, row in enumerate(_read_jsonl(jsonl_path), start=1):
        query_id = _extract_autoresearch_id(row, line_number)
        query = _extract_autoresearch_query(row, jsonl_path, line_number)
        category = _extract_autoresearch_category(row)
        if task is not None and category != task:
            continue
        gold_ids = _extract_autoresearch_arxiv_ids(row)
        queries.append(
            AgenticBenchmarkQuery(
                query_id=query_id,
                query=query,
                category=category,
                gold_arxiv_ids=gold_ids,
                metadata={
                    key: value
                    for key, value in row.items()
                    if key not in {"id", "query_id", "query", "question", "final_query"}
                },
            )
        )

    if not queries:
        raise ValueError(f"AutoResearchBench dataset produced no queries from {jsonl_path}.")

    return AgenticBenchmarkDataset(
        name="autoresearchbench",
        variant=task or "all",
        queries=tuple(queries),
        source_url=AUTORESEARCHBENCH_URL,
    )


def _deobfuscate_autoresearchbench(obf_path: Path, output_path: Path) -> None:
    payload = json.loads(obf_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid obfuscated payload in {obf_path}.")
    if payload.get("scheme") != _SCHEME_PUBLIC:
        raise ValueError(
            f"Unsupported AutoResearchBench scheme {payload.get('scheme')!r}."
        )
    metadata = payload.get("metadata")
    ciphertext_b64 = payload.get("ciphertext")
    if not isinstance(metadata, dict) or not isinstance(ciphertext_b64, str):
        raise ValueError(f"Malformed AutoResearchBench metadata or ciphertext in {obf_path}.")
    canary = metadata.get("canary_string")
    expected_sha256 = metadata.get("original_sha256")
    if not isinstance(canary, str) or not canary:
        raise ValueError(f"Missing canary_string in {obf_path}.")

    ciphertext = base64.b64decode(ciphertext_b64.encode("ascii"))
    digest = hashlib.sha256(canary.encode("utf-8")).digest()
    mask = digest * (len(ciphertext) // len(digest)) + digest[: len(ciphertext) % len(digest)]
    compressed = bytes(a ^ b for a, b in zip(ciphertext, mask))
    plaintext = gzip.decompress(compressed)

    if isinstance(expected_sha256, str):
        actual_sha256 = hashlib.sha256(plaintext).hexdigest()
        if actual_sha256 != expected_sha256:
            raise ValueError(
                f"AutoResearchBench SHA-256 mismatch: expected {expected_sha256}, "
                f"got {actual_sha256}."
            )

    with tempfile.NamedTemporaryFile(
        dir=output_path.parent, delete=False, prefix="arb-", suffix=".jsonl"
    ) as tmp:
        tmp.write(plaintext)
        temp_path = Path(tmp.name)
    temp_path.replace(output_path)


def _extract_autoresearch_id(row: dict[str, object], line_number: int) -> str:
    for key in ("query_id", "id", "task_id"):
        value = row.get(key)
        if isinstance(value, (str, int)) and str(value).strip():
            return str(value).strip()
    return f"arb-{line_number}"


def _extract_autoresearch_query(
    row: dict[str, object], path: Path, line_number: int
) -> str:
    for key in ("query", "question", "final_query", "prompt"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    raise ValueError(f"Missing query text in {path}:{line_number}.")


def _extract_autoresearch_category(row: dict[str, object]) -> str:
    for key in ("task_type", "type", "category", "paradigm"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            lowered = value.strip().lower()
            if "deep" in lowered:
                return "deep"
            if "wide" in lowered:
                return "wide"
            return lowered
    return "unknown"


def _extract_autoresearch_arxiv_ids(row: dict[str, object]) -> tuple[str, ...]:
    collected: list[str] = []
    for key in ("answer_arxiv_ids", "gold_arxiv_ids", "papers", "answer", "answers", "target"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            collected.append(normalize_arxiv_id(value))
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, str) and item.strip():
                    collected.append(normalize_arxiv_id(item))
                elif isinstance(item, dict):
                    for id_key in ("arxiv_id", "paper_id", "id"):
                        raw_id = item.get(id_key)
                        if isinstance(raw_id, str) and raw_id.strip():
                            collected.append(normalize_arxiv_id(raw_id))
                            break
    return tuple(dict.fromkeys(collected))


def _download_to_file(url: str, output_path: Path, label: str) -> None:
    request = Request(url, headers={"User-Agent": "PaperSearchAgent/0.1 benchmark loader"})
    try:
        response_context = urlopen(request, timeout=_DOWNLOAD_TIMEOUT_SECONDS)
    except URLError as error:
        raise RuntimeError(f"Could not download {label}: {error}") from error

    with response_context as response:
        content_length = response.headers.get("Content-Length")
        if content_length and int(content_length) > _MAX_DOWNLOAD_BYTES:
            raise ValueError(f"{label} exceeds the download size limit.")
        with tempfile.NamedTemporaryFile(
            dir=output_path.parent, delete=False, prefix="dl-", suffix=".tmp"
        ) as tmp:
            downloaded = 0
            while chunk := response.read(64 * 1024):
                downloaded += len(chunk)
                if downloaded > _MAX_DOWNLOAD_BYTES:
                    tmp_path = Path(tmp.name)
                    tmp.close()
                    tmp_path.unlink(missing_ok=True)
                    raise ValueError(f"{label} exceeds the download size limit.")
                tmp.write(chunk)
            temp_path = Path(tmp.name)
    temp_path.replace(output_path)


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    rows = []
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON in {path} at line {line_number}: {error}"
                ) from error
            if not isinstance(row, dict):
                raise ValueError(f"Expected a JSON object in {path}:{line_number}.")
            rows.append(row)
    return rows


def _required_str(
    row: dict[str, object], key: str, path: Path, line_number: int
) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Expected non-empty string {key!r} in {path}:{line_number}.")
    return value
