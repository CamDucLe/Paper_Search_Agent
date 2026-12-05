from __future__ import annotations

from dataclasses import dataclass

from src.agent.models import EvidenceSpan, Paper
from src.tools.paper_search import PaperSearchTool


@dataclass(frozen=True)
class RankedPaper:
    """A returned paper with no relevance judgement, as produced by a plain search."""

    paper: Paper
    evidence: tuple[EvidenceSpan, ...] = ()
    verified_criteria: tuple[str, ...] = ()


@dataclass(frozen=True)
class BaselineResult:
    """Result shape shared with the agent so the evaluation runner can score both."""

    query: str
    papers: tuple[RankedPaper, ...]
    iterations: int = 1
    stop_reason: str = "Top results of a single keyword search."
    evidence: tuple[str, ...] = ()
    llm_calls: int = 0
    provider_calls: int = 1
    evidence_claims: int = 0
    evidence_verified: int = 0


class KeywordBaseline:
    """One provider search with the original request and no LLM.

    It uses the same search tool, and therefore the same ranking, as the agent, so
    comparing it with the agent isolates what planning, judging and refinement add.
    """

    def __init__(self, tool: PaperSearchTool, top_k: int) -> None:
        if top_k <= 0:
            raise ValueError("top_k must be positive.")
        self.tool = tool
        self.top_k = top_k

    def search(self, query: str) -> BaselineResult:
        papers = self.tool.search(query, self.top_k)
        return BaselineResult(query=query, papers=tuple(RankedPaper(p) for p in papers))
