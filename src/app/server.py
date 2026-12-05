from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Iterator
from dataclasses import asdict
from pathlib import Path
from typing import Literal

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.agent.models import AgentEvent
from src.agent.paper_finder import PaperFinderAgent, PaperFinderConfig, create_paper_finder
from src.tools.rate_limit import RequestLimiter

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"
SEARCH_MODES = {
    "standard": {"max_iterations": 1},
    "deep": {"max_iterations": 3},
}


class SearchRequest(BaseModel):
    """A paper search submitted from the UI."""

    query: str = Field(min_length=1, max_length=2000)
    mode: Literal["standard", "deep"] = "standard"
    providers: Literal["arxiv", "semantic_scholar", "both"] = "arxiv"
    target_papers: Literal[10, 15, 20, 25] = 20
    results_per_query: Literal[10, 15, 20, 25] = 10


AgentFactory = Callable[[SearchRequest], PaperFinderAgent]


def create_app(agent_factory: AgentFactory | None = None) -> FastAPI:
    """Create the app; ``agent_factory`` lets tests inject a fake agent."""
    shared_limiter = RequestLimiter(min_interval_seconds=2.0)

    def default_factory(request: SearchRequest) -> PaperFinderAgent:
        providers = (
            ("arxiv", "semantic_scholar")
            if request.providers == "both"
            else (request.providers,)
        )
        return create_paper_finder(
            config=PaperFinderConfig(
                target_papers=request.target_papers,
                results_per_query=request.results_per_query,
                max_iterations=SEARCH_MODES[request.mode]["max_iterations"],
            ),
            providers=providers,
            limiter=shared_limiter,
        )

    factory = agent_factory or default_factory
    app = FastAPI(title="Paper Finder")
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.post("/api/search")
    def search(request: SearchRequest) -> StreamingResponse:
        return StreamingResponse(
            _ndjson(_run_search(factory, request)),
            media_type="application/x-ndjson",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    return app


def _run_search(factory: AgentFactory, request: SearchRequest) -> Iterator[dict[str, object]]:
    started = time.monotonic()
    try:
        agent = factory(request)
        for event in agent.stream(request.query):
            yield _event_payload(event, started)
    except Exception as error:
        # Headers are already sent once streaming starts, so the failure is
        # reported to the client as an explicit error event instead of a status.
        logger.exception("Paper search failed")
        yield {
            "type": "error",
            "error": f"{type(error).__name__}: {error}",
            "elapsed_seconds": round(time.monotonic() - started, 1),
        }


def _event_payload(event: AgentEvent, started: float) -> dict[str, object]:
    elapsed = round(time.monotonic() - started, 1)
    if event.result is not None:
        return {
            "type": "result",
            "elapsed_seconds": elapsed,
            "result": asdict(event.result),
        }
    return {
        "type": "progress",
        "stage": event.stage,
        "message": event.message,
        "data": event.data,
        "elapsed_seconds": elapsed,
    }


def _ndjson(payloads: Iterator[dict[str, object]]) -> Iterator[str]:
    for payload in payloads:
        yield json.dumps(payload, ensure_ascii=False, default=str) + "\n"


app = create_app()
