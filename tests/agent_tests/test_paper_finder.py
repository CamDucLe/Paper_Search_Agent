import json
from collections.abc import Sequence

import pytest

from src.agent.models import Paper
from src.agent.cli import build_parser
from src.agent.paper_finder import PaperFinderAgent, PaperFinderConfig, create_paper_finder


class FakeResponse:
    def __init__(self, payload: dict[str, object]) -> None:
        self.content = json.dumps(payload)


class FakeChatModel:
    def __init__(self, payloads: Sequence[dict[str, object]]) -> None:
        self.payloads = list(payloads)
        self.prompts: list[str] = []

    def invoke(self, prompt: str) -> FakeResponse:
        self.prompts.append(prompt)
        if not self.payloads:
            raise AssertionError("Unexpected Gemini invocation.")
        return FakeResponse(self.payloads.pop(0))


class FakeTool:
    def __init__(self, source: str, pages: dict[str, list[Paper]]) -> None:
        self.source = source
        self.pages = pages
        self.search_calls: list[tuple[str, int]] = []
        self.related_calls = 0

    def search(self, query: str, limit: int) -> list[Paper]:
        self.search_calls.append((query, limit))
        return self.pages.get(query, [])[:limit]

    def related(self, paper: Paper, limit: int) -> list[Paper]:
        self.related_calls += 1
        return self.pages.get(f"related:{paper.paper_id}", [])[:limit]


def paper(paper_id: str, title: str, source: str) -> Paper:
    return Paper(
        paper_id=paper_id,
        title=title,
        abstract=f"Abstract for {title}",
        year=2024,
        source=source,
    )


def test_agent_plans_retrieves_judges_rewrites_and_stops_at_target():
    p1 = paper("2401.1", "Paper one", "arxiv")
    p2 = paper("200", "Paper two", "semantic_scholar")
    irrelevant = paper("201", "Irrelevant paper", "semantic_scholar")
    p1_duplicate = paper("2401.1", "Paper one duplicate", "arxiv")

    first_tool = FakeTool(
        "arxiv",
        {"original query": [p1], "better query": [p1_duplicate]},
    )
    second_tool = FakeTool(
        "semantic_scholar",
        {
            "original query": [irrelevant],
            "better query": [p2],
            "related:200": [],
        },
    )
    model = FakeChatModel(
        [
            {
                "content": "paper search intent",
                "criteria": ["criterion A"],
                "search_queries": ["original query"],
                "suggested_titles": [],
            },
            {
                "judgements": [
                    {
                        "key": "arxiv:2401.1",
                        "relevance": 2,
                        "rationale": "Direct match.",
                        "matched_criteria": ["criterion A"],
                    },
                    {
                        "key": "semantic_scholar:201",
                        "relevance": 0,
                        "rationale": "Off topic.",
                        "matched_criteria": [],
                    },
                ]
            },
            {
                "stop": False,
                "reason": "Missing one strongly relevant paper.",
                "next_queries": ["better query"],
            },
            {
                "judgements": [
                    {
                        "key": "semantic_scholar:200",
                        "relevance": 2,
                        "rationale": "Directly addresses the request.",
                        "matched_criteria": ["criterion A"],
                    }
                ]
            },
        ]
    )
    agent = PaperFinderAgent(
        [first_tool, second_tool],
        chat_model=model,
        config=PaperFinderConfig(target_papers=2, max_iterations=3),
    )

    result = agent.search("Which papers address criterion A?")

    assert result.iterations == 2
    assert [item.paper.paper_id for item in result.papers] == ["2401.1", "200"]
    assert result.stop_reason == (
        "Reached target of 2 highly relevant papers (2 found); returning the top 2."
    )
    assert second_tool.related_calls >= 1
    assert sum(len(calls) for calls in [first_tool.search_calls]) == 2
    assert result.evidence[-1].startswith("Stopped at target")


def test_agent_stops_at_iteration_limit_without_fabricating_success():
    source = paper("2401.1", "Some paper", "arxiv")
    tool = FakeTool("arxiv", {"query": [source]})
    model = FakeChatModel(
        [
            {
                "content": "intent",
                "criteria": ["criterion"],
                "search_queries": ["query"],
                "suggested_titles": [],
            },
            {
                "judgements": [
                    {
                        "key": "arxiv:2401.1",
                        "relevance": 1,
                        "rationale": "Partial match.",
                        "matched_criteria": [],
                    }
                ]
            },
        ]
    )
    agent = PaperFinderAgent(
        [tool],
        chat_model=model,
        config=PaperFinderConfig(target_papers=20, max_iterations=1),
    )

    result = agent.search("find papers")

    assert result.iterations == 1
    assert result.papers == ()
    assert result.stop_reason == "Reached iteration limit 1 with 0 highly relevant papers."


def test_restores_correctly_keyed_gemini_judgements_to_paper_order():
    p1 = paper("1", "Paper one", "arxiv")
    p2 = paper("2", "Paper two", "arxiv")
    tool = FakeTool("arxiv", {"query": [p1, p2]})
    model = FakeChatModel(
        [
            {
                "content": "intent",
                "criteria": ["criterion"],
                "search_queries": ["query"],
                "suggested_titles": [],
            },
            {
                "judgements": [
                    {
                        "key": "arxiv:2",
                        "relevance": 2,
                        "rationale": "Second match.",
                        "matched_criteria": ["criterion"],
                    },
                    {
                        "key": "arxiv:1",
                        "relevance": 0,
                        "rationale": "First mismatch.",
                        "matched_criteria": [],
                    },
                ]
            },
        ]
    )
    agent = PaperFinderAgent(
        [tool],
        chat_model=model,
        config=PaperFinderConfig(max_iterations=1),
    )

    result = agent.search("find papers")

    assert [(item.paper.paper_id, item.relevance) for item in result.papers] == [("2", 2)]


def test_rejects_a_wrongly_keyed_gemini_judgement():
    source = paper("2401.1", "Paper", "arxiv")
    tool = FakeTool("arxiv", {"query": [source]})
    model = FakeChatModel(
        [
            {
                "content": "intent",
                "criteria": [],
                "search_queries": ["query"],
                "suggested_titles": [],
            },
            {
                "judgements": [
                    {
                        "key": "arxiv:wrong",
                        "relevance": 2,
                        "rationale": "Wrong key.",
                        "matched_criteria": [],
                    }
                ]
            },
        ]
    )
    agent = PaperFinderAgent([tool], chat_model=model)

    with pytest.raises(ValueError, match="out of order or wrong-keyed"):
        agent.search("find papers")


def test_requires_tools_and_nonempty_query():
    with pytest.raises(ValueError, match="At least one"):
        PaperFinderAgent([], chat_model=FakeChatModel([]))

    agent = PaperFinderAgent(
        [FakeTool("arxiv", {})],
        chat_model=FakeChatModel([]),
    )
    with pytest.raises(ValueError, match="must not be empty"):
        agent.search("   ")


def test_cli_exposes_evidence_mode():
    args = build_parser().parse_args(["find papers", "--evidence-mode", "enforce"])

    assert args.evidence_mode == "enforce"


def test_factory_rejects_unknown_provider(monkeypatch):
    monkeypatch.setattr(
        "src.agent.paper_finder.PaperFinderAgent._default_chat_model",
        lambda self: FakeChatModel([]),
    )

    with pytest.raises(ValueError, match="Unknown provider"):
        create_paper_finder(providers=("unknown",))

    assert [tool.source for tool in create_paper_finder().tools] == ["arxiv"]
    both = create_paper_finder(providers=("arxiv", "semantic_scholar"))
    assert [tool.source for tool in both.tools] == ["arxiv", "semantic_scholar"]



def test_stop_reason_distinguishes_found_papers_from_returned_target():
    papers = [paper(f"2401.{i}", f"Paper {i}", "arxiv") for i in range(3)]
    tool = FakeTool("arxiv", {"query": papers})
    model = FakeChatModel(
        [
            {
                "content": "intent",
                "criteria": ["criterion"],
                "search_queries": ["query"],
                "suggested_titles": [],
            },
            {
                "judgements": [
                    {
                        "key": item.deduplication_key,
                        "relevance": 2,
                        "rationale": "Match.",
                        "matched_criteria": ["criterion"],
                    }
                    for item in papers
                ]
            },
        ]
    )
    agent = PaperFinderAgent(
        [tool], chat_model=model, config=PaperFinderConfig(target_papers=1, max_iterations=1)
    )

    result = agent.search("find papers")

    assert len(result.papers) == 1
    assert result.stop_reason == (
        "Reached target of 1 highly relevant papers (3 found); returning the top 1."
    )


def test_stream_emits_one_event_per_node_then_the_final_result():
    source = paper("2401.1", "Paper", "arxiv")
    tool = FakeTool("arxiv", {"query": [source]})
    model = FakeChatModel(
        [
            {
                "content": "intent",
                "criteria": ["criterion"],
                "search_queries": ["query"],
                "suggested_titles": [],
            },
            {
                "judgements": [
                    {
                        "key": "arxiv:2401.1",
                        "relevance": 2,
                        "rationale": "Match.",
                        "matched_criteria": ["criterion"],
                    }
                ]
            },
        ]
    )
    agent = PaperFinderAgent(
        [tool], chat_model=model, config=PaperFinderConfig(target_papers=1, max_iterations=1)
    )

    events = list(agent.stream("find papers"))

    assert [event.stage for event in events] == ["plan", "retrieve", "assess", "decide", "result"]
    assert events[0].data["plan"]["criteria"] == ["criterion"]
    assert events[2].data == {"iteration": 1, "judged": 1, "highly_relevant": 1}
    assert events[-1].result is not None
    assert events[-1].result.papers[0].paper.paper_id == "2401.1"


def _evidence_agent(mode, evidence_for_p1, evidence_for_p2):
    p1 = Paper("2401.1", "First", "alpha beta gamma delta epsilon zeta", 2024, "arxiv",
               aliases=("arxiv:2401.1",))
    p2 = Paper("2401.2", "Second", "eta theta iota kappa lambda mu", 2024, "arxiv",
               aliases=("arxiv:2401.2",))
    tool = FakeTool("arxiv", {"query": [p1, p2]})
    model = FakeChatModel(
        [
            {
                "content": "intent",
                "criteria": ["criterion"],
                "search_queries": ["query"],
                "suggested_titles": [],
            },
            {
                "judgements": [
                    {
                        "key": "arxiv:2401.1",
                        "relevance": 2,
                        "rationale": "Match.",
                        "matched_criteria": ["criterion"],
                        "evidence": evidence_for_p1,
                    },
                    {
                        "key": "arxiv:2401.2",
                        "relevance": 2,
                        "rationale": "Match.",
                        "matched_criteria": ["criterion"],
                        "evidence": evidence_for_p2,
                    },
                ]
            },
        ]
    )
    agent = PaperFinderAgent(
        [tool],
        chat_model=model,
        config=PaperFinderConfig(target_papers=5, max_iterations=1, evidence_mode=mode),
    )
    return agent, model


GOOD = [{"criterion": "criterion", "quote": "alpha beta gamma delta epsilon"}]
INVENTED = [{"criterion": "criterion", "quote": "a sentence that is not in the abstract"}]


def test_enforce_mode_drops_papers_whose_quotes_cannot_be_verified():
    agent, model = _evidence_agent("enforce", GOOD, INVENTED)

    result = agent.search("find papers")

    assert [item.paper.paper_id for item in result.papers] == ["2401.1"]
    assert result.papers[0].matched_criteria == ("criterion",)
    assert (result.evidence_claims, result.evidence_verified) == (2, 1)
    assert "character for character" in model.prompts[1]


def test_audit_mode_reports_unverified_claims_but_keeps_the_paper():
    agent, _ = _evidence_agent("audit", GOOD, INVENTED)

    result = agent.search("find papers")

    assert [item.paper.paper_id for item in result.papers] == ["2401.1", "2401.2"]
    assert [s.verified for s in result.papers[1].evidence] == [False]
    assert (result.evidence_claims, result.evidence_verified) == (2, 1)


def test_off_mode_does_not_ask_for_quotes_and_counts_calls():
    agent, model = _evidence_agent("off", GOOD, INVENTED)

    result = agent.search("find papers")

    assert "character for character" not in model.prompts[1]
    assert (result.evidence_claims, result.evidence_verified) == (0, 0)
    assert (result.llm_calls, result.provider_calls) == (2, 1)


def test_invalid_evidence_mode_is_rejected():
    with pytest.raises(ValueError, match="evidence_mode"):
        PaperFinderConfig(evidence_mode="strict")
