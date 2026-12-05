from __future__ import annotations

import json
import os
from pathlib import Path
from typing import cast

from huggingface_hub import hf_hub_download


DEFAULT_BENCHMARK_CACHE = Path("benchmarks")
ASTA_BENCH_DATASET_REPO = "allenai/asta-bench"
ASTA_BENCH_DATASET_REVISION = "a600dc767f850385f4664772e3ba7a7f8be17d5e"


def get_huggingface_token(token: str | None = None) -> str | None:
    """Return an explicit or environment-provided Hugging Face token."""
    return token or os.getenv("HF_TOKEN") or os.getenv("HF_ACCESS_TOKEN")


def download_asta_file(
    filename: str,
    data_dir: Path,
    *,
    download: bool,
    token: str | None = None,
) -> Path:
    """Download a file from the pinned, gated AstaBench dataset repository."""
    local_path = Path(data_dir) / filename
    if local_path.is_file():
        return local_path
    if not download:
        raise FileNotFoundError(f"Cached AstaBench file is missing: {local_path}")

    Path(data_dir).mkdir(parents=True, exist_ok=True)
    downloaded_path = hf_hub_download(
        repo_id=ASTA_BENCH_DATASET_REPO,
        filename=filename,
        repo_type="dataset",
        revision=ASTA_BENCH_DATASET_REVISION,
        token=get_huggingface_token(token),
        local_dir=str(data_dir),
    )

    return Path(downloaded_path)


def read_json_records(path: Path) -> list[dict[str, object]]:
    """Read JSON arrays, single objects, or JSON Lines as record dictionaries."""
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError(f"Dataset file is empty: {path}")

    try:
        payload: object = json.loads(text)
    except json.JSONDecodeError:
        records: list[object] = []
        for line_number, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON in {path} at line {line_number}: {error}"
                ) from error
    else:
        if isinstance(payload, dict) and isinstance(payload.get("data"), list):
            records = cast(list[object], payload["data"])
        elif isinstance(payload, list):
            records = payload
        else:
            records = [payload]

    if not records:
        raise ValueError(f"Dataset file contains no records: {path}")
    if any(not isinstance(record, dict) for record in records):
        raise ValueError(f"Expected every dataset row in {path} to be a JSON object.")
    return cast(list[dict[str, object]], records)
