import json
import re

from fastapi.testclient import TestClient

from src.agent.models import AgentEvent, AgentResult, JudgedPaper, Paper, RelevanceLevel
from src.app.server import SearchRequest, create_app


class FakeAgent:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail

    def stream(self, query: str):
        yield AgentEvent(stage="plan", message="Planned 1 search formulations.", data={"plan": {}})
        if self.fail:
            raise RuntimeError("provider exploded")
        paper = Paper(
            paper_id="2401.00001",
            title="A <b>title</b>",
            abstract="Abstract",
            year=2024,
            source="arxiv",
            url="http://arxiv.org/abs/2401.00001v1",
            authors=("Ada Lovelace",),
        )
        yield AgentEvent(
            stage="result",
            message="done",
            data={},
            result=AgentResult(
                query=query,
                papers=(
                    JudgedPaper(
                        paper=paper,
                        relevance=RelevanceLevel.HIGHLY_RELEVANT,
                        rationale="Match.",
                        matched_criteria=("criterion",),
                    ),
                ),
                iterations=1,
                stop_reason="Reached target.",
                evidence=("trace",),
            ),
        )


def _events(response) -> list[dict]:
    return [json.loads(line) for line in response.text.splitlines() if line]


def test_search_streams_progress_then_result_as_ndjson():
    requests: list[SearchRequest] = []

    def factory(request: SearchRequest):
        requests.append(request)
        return FakeAgent()

    client = TestClient(create_app(factory))

    response = client.post(
        "/api/search",
        json={
            "query": "efficient attention",
            "mode": "deep",
            "results_per_query": 25,
            "target_papers": 15,
        },
    )

    assert response.headers["content-type"].startswith("application/x-ndjson")
    events = _events(response)
    assert [event["type"] for event in events] == ["progress", "result"]
    assert events[0]["stage"] == "plan"
    paper = events[1]["result"]["papers"][0]
    assert paper["paper"]["authors"] == ["Ada Lovelace"]
    assert paper["relevance"] == 2
    assert requests[0].mode == "deep"
    assert requests[0].providers == "arxiv"
    assert (requests[0].results_per_query, requests[0].target_papers) == (25, 15)


def test_defaults_are_ten_results_per_query_and_twenty_target_papers():
    seen: list[SearchRequest] = []
    client = TestClient(create_app(lambda request: seen.append(request) or FakeAgent()))

    client.post("/api/search", json={"query": "x"})

    assert (seen[0].mode, seen[0].results_per_query, seen[0].target_papers) == ("standard", 10, 20)


def test_agent_failure_is_reported_as_an_explicit_error_event():
    client = TestClient(create_app(lambda request: FakeAgent(fail=True)))

    events = _events(client.post("/api/search", json={"query": "anything"}))

    assert events[-1]["type"] == "error"
    assert events[-1]["error"] == "RuntimeError: provider exploded"
    assert all(event["type"] != "result" for event in events)


def test_invalid_requests_are_rejected_before_streaming():
    client = TestClient(create_app(lambda request: FakeAgent()))

    assert client.post("/api/search", json={"query": ""}).status_code == 422
    assert client.post("/api/search", json={"query": "x", "mode": "turbo"}).status_code == 422
    assert client.post("/api/search", json={"query": "x", "target_papers": 500}).status_code == 422
    assert client.post("/api/search", json={"query": "x", "target_papers": 12}).status_code == 422
    assert client.post("/api/search", json={"query": "x", "results_per_query": 5}).status_code == 422


def test_index_and_static_assets_are_served():
    client = TestClient(create_app(lambda request: FakeAgent()))

    index = client.get("/")
    script = client.get("/static/app.js")

    assert index.status_code == 200
    assert "Paper Finder" in index.text
    assert script.status_code == 200
    assert "innerHTML" not in script.text
    for select_id in ("results-per-query", "target-papers"):
        select = re.search(rf'<select id="{select_id}">(.*?)</select>', index.text, re.DOTALL)
        assert select is not None
        assert re.findall(r'<option value="(\d+)"', select.group(1)) == ["10", "15", "20", "25"]


def test_default_factory_maps_request_to_agent_config(monkeypatch):
    captured = []

    def fake_create_paper_finder(*, config, providers, limiter):
        captured.append((config, providers))
        return FakeAgent()

    monkeypatch.setattr("src.app.server.create_paper_finder", fake_create_paper_finder)
    client = TestClient(create_app())

    for mode in ("standard", "deep"):
        client.post(
            "/api/search",
            json={"query": "x", "mode": mode, "results_per_query": 15, "target_papers": 25},
        )

    standard, deep = (config for config, _ in captured)
    assert (standard.max_iterations, deep.max_iterations) == (1, 3)
    assert (standard.results_per_query, standard.target_papers) == (15, 25)
    assert captured[0][1] == ("arxiv",)
