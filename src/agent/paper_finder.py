from __future__ import annotations

import json
import os
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Protocol, TypedDict

from langgraph.graph import END, START, StateGraph

from src.agent.evidence import build_evidence
from src.agent.models import AgentEvent, AgentResult, JudgedPaper, Paper, RelevanceLevel
from src.tools.paper_search import PaperSearchTool
from src.tools.rate_limit import RequestLimiter

_MAX_SEARCH_QUERIES = 4
_MAX_TOTAL_QUERIES = 5
_ASSESSMENT_BATCH_SIZE = 16
_MAX_CITATION_SEEDS = 5
EVIDENCE_MODES = ("off", "audit", "enforce")


class ChatResponse(Protocol):
    content: str | list[str | dict[str, object]]


class ChatModel(Protocol):
    def invoke(self, prompt: str) -> ChatResponse: ...


class QueryPlan(TypedDict):
    content: str
    criteria: list[str]
    search_queries: list[str]
    suggested_titles: list[str]


class PaperFinderState(TypedDict):
    query: str
    plan: QueryPlan
    search_queries: list[str]
    candidates: list[Paper]
    judged: list[JudgedPaper]
    judged_keys: list[str]
    iteration: int
    target_papers: int
    stop_reason: str
    should_continue: bool
    trace: list[str]


@dataclass(frozen=True)
class PaperFinderConfig:
    """User-facing controls for bounded search cost."""

    target_papers: int = 20
    max_iterations: int = 3
    results_per_query: int = 10
    results_per_citation_seed: int = 8
    model_name: str = "gemini-3.5-flash-lite"
    evidence_mode: str = "off"

    def __post_init__(self) -> None:
        if self.evidence_mode not in EVIDENCE_MODES:
            raise ValueError(f"evidence_mode must be one of {', '.join(EVIDENCE_MODES)}.")
        if self.target_papers <= 0:
            raise ValueError("target_papers must be positive.")
        if not 1 <= self.max_iterations <= 3:
            raise ValueError("max_iterations must be between 1 and 3.")
        if self.results_per_query <= 0 or self.results_per_citation_seed <= 0:
            raise ValueError("Result limits must be positive.")


class PaperFinderAgent:
    """Gemini/LangGraph paper finder with bounded hybrid search and citation expansion."""

    def __init__(
        self,
        tools: Sequence[PaperSearchTool],
        *,
        config: PaperFinderConfig | None = None,
        chat_model: ChatModel | None = None,
    ) -> None:
        if not tools:
            raise ValueError("At least one paper-search tool is required.")
        self.tools = tuple(tools)
        self.config = config or PaperFinderConfig()
        self.chat_model = chat_model or self._default_chat_model()
        self.graph = self._build_graph()
        self._llm_calls = 0
        self._provider_calls = 0

    def search(self, query: str) -> AgentResult:
        """Run the graph to completion and return the final result."""
        result = None
        for event in self.stream(query):
            result = event.result or result
        if result is None:
            raise RuntimeError("The paper-finder graph finished without a result.")
        return result

    def stream(self, query: str) -> Iterator[AgentEvent]:
        """Yield one event per finished graph node, then a final ``result`` event."""
        if not query.strip():
            raise ValueError("Paper search query must not be empty.")
        self._llm_calls = 0
        self._provider_calls = 0
        state: dict[str, object] = {
            "query": query.strip(),
            "plan": {
                "content": query.strip(),
                "criteria": [],
                "search_queries": [],
                "suggested_titles": [],
            },
            "search_queries": [],
            "candidates": [],
            "judged": [],
            "judged_keys": [],
            "iteration": 0,
            "target_papers": self.config.target_papers,
            "stop_reason": "",
            "should_continue": True,
            "trace": [],
        }
        for update in self.graph.stream(state, stream_mode="updates"):
            for node, delta in update.items():
                state.update(delta)
                yield self._progress_event(node, state)
        yield AgentEvent(
            stage="result",
            message=str(state["stop_reason"]),
            data={},
            result=self._build_result(query, state),
        )

    def _is_relevant(self, item: JudgedPaper) -> bool:
        """Highly relevant; in ``enforce`` mode also backed by a verified quote."""
        if item.relevance != RelevanceLevel.HIGHLY_RELEVANT:
            return False
        return self.config.evidence_mode != "enforce" or bool(item.verified_criteria)

    def _progress_event(self, node: str, state: dict[str, object]) -> AgentEvent:
        trace = state["trace"]
        message = trace[-1] if isinstance(trace, list) and trace else node
        judged = state["judged"]
        highly_relevant = sum(self._is_relevant(item) for item in judged)
        data: dict[str, object] = {"iteration": state["iteration"]}
        if node == "plan":
            data["plan"] = state["plan"]
            data["search_queries"] = state["search_queries"]
        elif node == "retrieve":
            data["candidates"] = len(state["candidates"])
            data["search_queries"] = state["search_queries"]
        elif node == "assess":
            data["judged"] = len(judged)
            data["highly_relevant"] = highly_relevant
        elif node == "decide":
            data["highly_relevant"] = highly_relevant
            data["should_continue"] = state["should_continue"]
            data["stop_reason"] = state["stop_reason"]
            data["search_queries"] = state["search_queries"]
        return AgentEvent(stage=node, message=message, data=data)

    def _build_result(self, query: str, state: dict[str, object]) -> AgentResult:
        judged_papers = state["judged"]
        highly_relevant = [judged for judged in judged_papers if self._is_relevant(judged)]
        ranked = sorted(
            highly_relevant,
            key=lambda item: (
                -item.relevance,
                -len(item.matched_criteria),
                -(item.paper.year or 0),
                item.paper.source,
                item.paper.paper_id,
            ),
        )[: self.config.target_papers]
        return AgentResult(
            query=query,
            papers=tuple(ranked),
            iterations=state["iteration"],
            stop_reason=state["stop_reason"],
            evidence=tuple(state["trace"]),
            llm_calls=self._llm_calls,
            provider_calls=self._provider_calls,
            evidence_claims=sum(len(item.evidence) for item in judged_papers),
            evidence_verified=sum(
                span.verified for item in judged_papers for span in item.evidence
            ),
        )

    def _default_chat_model(self) -> ChatModel:
        api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("PaperFinderAgent requires GOOGLE_API_KEY or GEMINI_API_KEY.")
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=self.config.model_name,
            google_api_key=api_key,
        )

    def _build_graph(self):
        graph = StateGraph(PaperFinderState)
        graph.add_node("plan", self._plan)
        graph.add_node("retrieve", self._retrieve)
        graph.add_node("assess", self._assess)
        graph.add_node("decide", self._decide)
        graph.add_edge(START, "plan")
        graph.add_edge("plan", "retrieve")
        graph.add_edge("retrieve", "assess")
        graph.add_edge("assess", "decide")
        graph.add_conditional_edges(
            "decide",
            lambda state: "continue" if state["should_continue"] else "finish",
            {"continue": "retrieve", "finish": END},
        )
        return graph.compile()

    def _plan(self, state: PaperFinderState) -> dict[str, object]:
        response = self._invoke_json(
            (
                "Analyze this scholarly paper-finding request and return one JSON object.\n"
                "Fields: content (concise subject), criteria (3-6 observable relevance "
                "criteria), search_queries (up to four complementary lexical/semantic "
                "queries), suggested_titles (up to three possible landmark paper titles; "
                "do not invent if unknown).\n"
                "Return only JSON. Preserve metadata constraints and the original intent.\n\n"
                f"Query: {state['query']}"
            )
        )
        plan = QueryPlan(
            content=_required_string(response, "content"),
            criteria=_string_list(response.get("criteria"), "criteria")[:6],
            search_queries=_unique_strings(
                _string_list(response.get("search_queries"), "search_queries")
            )[:_MAX_SEARCH_QUERIES],
            suggested_titles=_unique_strings(
                _string_list(response.get("suggested_titles"), "suggested_titles")
            )[:3],
        )
        queries = [*plan["search_queries"], *plan["suggested_titles"]]
        if not queries:
            queries = [plan["content"]]
        bounded_queries = _unique_strings(queries)[:_MAX_TOTAL_QUERIES]
        return {
            "plan": plan,
            "search_queries": bounded_queries,
            "trace": [f"Planned {len(bounded_queries)} search formulations."],
        }

    def _retrieve(self, state: PaperFinderState) -> dict[str, object]:
        iteration = state["iteration"] + 1
        candidate_by_key = {paper.deduplication_key: paper for paper in state["candidates"]}
        provider_calls = 0
        for query in state["search_queries"]:
            for tool in self.tools:
                papers = tool.search(query, self.config.results_per_query)
                provider_calls += 1
                for paper in papers:
                    candidate_by_key.setdefault(paper.deduplication_key, paper)

        if iteration > 1:
            seeds = [item.paper for item in state["judged"] if self._is_relevant(item)][
                :_MAX_CITATION_SEEDS
            ]
            for seed in seeds:
                for tool in self.tools:
                    related = tool.related(seed, self.config.results_per_citation_seed)
                    if related:
                        provider_calls += 1
                        for paper in related:
                            candidate_by_key.setdefault(paper.deduplication_key, paper)

        self._provider_calls += provider_calls
        candidates = list(candidate_by_key.values())
        trace = [
            *state["trace"],
            (
                f"Iteration {iteration}: {provider_calls} provider calls, "
                f"{len(candidates)} unique candidates."
            ),
        ]
        return {
            "candidates": candidates,
            "iteration": iteration,
            "trace": trace,
        }

    def _assess(self, state: PaperFinderState) -> dict[str, object]:
        judged_by_key = {item.paper.deduplication_key: item for item in state["judged"]}
        pending = [
            paper
            for paper in state["candidates"]
            if paper.deduplication_key not in judged_by_key
        ]
        for start in range(0, len(pending), _ASSESSMENT_BATCH_SIZE):
            batch = pending[start : start + _ASSESSMENT_BATCH_SIZE]
            judgements = self._judge_batch(state, batch)
            for paper, judgement in zip(batch, judgements, strict=True):
                judged_by_key[paper.deduplication_key] = judgement

        judged = list(judged_by_key.values())
        highly_relevant = sum(self._is_relevant(item) for item in judged)
        return {
            "judged": judged,
            "judged_keys": list(judged_by_key),
            "trace": [
                *state["trace"],
                (
                    f"Iteration {state['iteration']} relevance: "
                    f"{highly_relevant} highly relevant of {len(judged)} judged."
                ),
            ],
        }

    def _judge_batch(
        self,
        state: PaperFinderState,
        papers: Sequence[Paper],
    ) -> list[JudgedPaper]:
        payload = [
            {
                "key": paper.deduplication_key,
                "title": paper.title,
                "abstract": paper.abstract,
                "year": paper.year,
            }
            for paper in papers
        ]
        evidence_rule = (
            "For each criterion a paper satisfies, add an item to 'evidence' with "
            "'criterion' (copied exactly from the Criteria list) and 'quote' (a "
            "contiguous passage of at most 30 words copied character for character from "
            "that paper's title or abstract; never paraphrase). List a criterion only if "
            "a passage supports it. Papers with relevance 0 need no evidence. "
            if self.config.evidence_mode != "off"
            else ""
        )
        response = self._invoke_json(
            (
                "Judge each paper for the research request. Return a JSON object with a "
                "'judgements' array with exactly one item for each paper. Each item needs key, "
                "relevance (0 not relevant, 1 somewhat, 2 highly), rationale, and "
                "matched_criteria (array)"
                + (", and evidence (array). " if evidence_rule else ". ")
                + "Use only title and abstract evidence; do not claim details absent "
                "from them. "
                + evidence_rule
                + "\n\n"
                f"Original query: {state['query']}\n"
                f"Criteria: {json.dumps(state['plan']['criteria'], ensure_ascii=False)}\n"
                f"Papers: {json.dumps(payload, ensure_ascii=False)}"
            )
        )
        rows = response.get("judgements")
        if not isinstance(rows, list) or len(rows) != len(papers):
            raise ValueError("Gemini relevance response must contain one judgement per paper.")
        rows_by_key: dict[str, dict[str, object]] = {}
        for row in rows:
            if not isinstance(row, dict) or not isinstance(row.get("key"), str):
                raise ValueError("Gemini relevance judgements are out of order or wrong-keyed.")
            key = row["key"]
            if key in rows_by_key:
                raise ValueError("Gemini relevance judgements are out of order or wrong-keyed.")
            rows_by_key[key] = row
        expected_keys = {paper.deduplication_key for paper in papers}
        if rows_by_key.keys() != expected_keys:
            raise ValueError("Gemini relevance judgements are out of order or wrong-keyed.")

        judgements = []
        for paper in papers:
            row = rows_by_key[paper.deduplication_key]
            score = row.get("relevance")
            if isinstance(score, bool) or not isinstance(score, int) or score not in {0, 1, 2}:
                raise ValueError("Gemini relevance must be 0, 1, or 2.")
            matched = tuple(_string_list(row.get("matched_criteria"), "matched_criteria"))
            evidence = (
                build_evidence(row.get("evidence"), paper, state["plan"]["criteria"])
                if self.config.evidence_mode != "off"
                else ()
            )
            if self.config.evidence_mode == "enforce":
                matched = tuple(dict.fromkeys(s.criterion for s in evidence if s.verified))
            judgements.append(
                JudgedPaper(
                    paper=paper,
                    relevance=RelevanceLevel(score),
                    rationale=_required_string(row, "rationale"),
                    matched_criteria=matched,
                    evidence=evidence,
                )
            )
        return judgements

    def _decide(self, state: PaperFinderState) -> dict[str, object]:
        highly_relevant = [item for item in state["judged"] if self._is_relevant(item)]
        if len(highly_relevant) >= state["target_papers"]:
            return {
                "should_continue": False,
                "stop_reason": (
                    f"Reached target of {state['target_papers']} highly relevant papers "
                    f"({len(highly_relevant)} found); returning the top "
                    f"{state['target_papers']}."
                ),
                "trace": [
                    *state["trace"],
                    f"Stopped at target of {state['target_papers']} highly relevant papers.",
                ],
            }
        if state["iteration"] >= self.config.max_iterations:
            return {
                "should_continue": False,
                "stop_reason": (
                    f"Reached iteration limit {self.config.max_iterations} with "
                    f"{len(highly_relevant)} highly relevant papers."
                ),
                "trace": [
                    *state["trace"],
                    f"Stopped at iteration limit {self.config.max_iterations}.",
                ],
            }

        evidence = [
            {
                "title": item.paper.title,
                "abstract": item.paper.abstract,
                "source": item.paper.source,
            }
            for item in highly_relevant[:10]
        ]
        response = self._invoke_json(
            (
                "Assess query coverage after the papers found so far. Return one JSON "
                "object with stop (boolean), reason, and next_queries (up to four new "
                "queries). Stop only if the current evidence adequately addresses the "
                "request; otherwise propose queries that explore missing aspects, plus "
                "citation expansion where useful. Return only JSON.\n\n"
                f"Original query: {state['query']}\n"
                f"Criteria: {json.dumps(state['plan']['criteria'], ensure_ascii=False)}\n"
                f"Current highly relevant papers: {json.dumps(evidence, ensure_ascii=False)}"
            )
        )
        stop = response.get("stop")
        if not isinstance(stop, bool):
            raise ValueError("Gemini coverage response must contain boolean 'stop'.")
        if stop:
            return {
                "should_continue": False,
                "stop_reason": _required_string(response, "reason"),
                "trace": [*state["trace"], "Gemini coverage check stopped the search."],
            }
        next_queries = _unique_strings(
            _string_list(response.get("next_queries"), "next_queries")
        )[:_MAX_SEARCH_QUERIES]
        if not next_queries:
            return {
                "should_continue": False,
                "stop_reason": "Coverage check requested continuation without usable queries.",
                "trace": [*state["trace"], "No usable follow-up queries were produced."],
            }
        return {
            "should_continue": True,
            "search_queries": next_queries,
            "trace": [
                *state["trace"],
                f"Coverage gap identified: {_required_string(response, 'reason')}",
            ],
        }

    def _invoke_json(self, prompt: str) -> dict[str, object]:
        self._llm_calls += 1
        content = self.chat_model.invoke(prompt).content
        if isinstance(content, list):
            text = "".join(
                block.get("text", "")
                if isinstance(block, dict) and isinstance(block.get("text"), str)
                else str(block)
                if isinstance(block, str)
                else ""
                for block in content
            )
        elif isinstance(content, str):
            text = content
        else:
            raise TypeError("Gemini returned unsupported response content.")
        text = text.strip()
        if text.startswith("```"):
            text = text.strip("`")
            if text.startswith("json"):
                text = text[4:]
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as error:
            raise ValueError(f"Gemini must return valid JSON: {error}") from error
        if not isinstance(payload, dict):
            raise ValueError("Gemini response must be a JSON object.")
        return payload


def create_paper_finder(
    *,
    config: PaperFinderConfig | None = None,
    semantic_scholar_token: str | None = None,
    providers: Sequence[str] = ("arxiv",),
    limiter: RequestLimiter | None = None,
) -> PaperFinderAgent:
    """Create the production agent with explicitly selected provider adapters."""
    from src.tools.paper_search import ArxivSearchTool, SemanticScholarSearchTool

    limiter = limiter or RequestLimiter(min_interval_seconds=2.0)
    supported = {"arxiv", "semantic_scholar"}
    selected = tuple(dict.fromkeys(providers))
    unknown = set(selected).difference(supported)
    if unknown:
        raise ValueError(f"Unknown provider(s): {', '.join(sorted(unknown))}.")
    if not selected:
        raise ValueError("At least one provider must be selected.")
    tools: list[PaperSearchTool] = []
    if "arxiv" in selected:
        tools.append(ArxivSearchTool(limiter=limiter))
    if "semantic_scholar" in selected:
        tools.append(SemanticScholarSearchTool(api_key=semantic_scholar_token, limiter=limiter))
    return PaperFinderAgent(
        tools,
        config=config,
    )


def _required_string(row: dict[str, object], key: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Gemini JSON field {key!r} must be a non-empty string.")
    return value.strip()


def _string_list(value: object, key: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list) or any(
        not isinstance(item, str) or not item.strip() for item in value
    ):
        raise ValueError(f"Gemini JSON field {key!r} must be a string array.")
    return [item.strip() for item in value]


def _unique_strings(values: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(value for value in values if value.strip()))

