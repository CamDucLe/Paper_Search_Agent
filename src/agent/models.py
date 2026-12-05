from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum


class RelevanceLevel(IntEnum):
    """LLM relevance judgement for a paper against the original request."""

    NOT_RELEVANT = 0
    SOMEWHAT_RELEVANT = 1
    HIGHLY_RELEVANT = 2


@dataclass(frozen=True)
class Paper:
    """Normalized paper metadata used throughout the search graph."""

    paper_id: str
    title: str
    abstract: str
    year: int | None
    source: str
    url: str | None = None
    aliases: tuple[str, ...] = ()
    authors: tuple[str, ...] = ()

    @property
    def deduplication_key(self) -> str:
        return self.aliases[0] if self.aliases else f"{self.source}:{self.paper_id}"


@dataclass(frozen=True)
class EvidenceSpan:
    """A quote the judge cites for one criterion, and whether it was checked.

    ``verified`` is set by code, never by the model: it is true only when the
    quote occurs verbatim (ignoring case, spacing and punctuation) in the
    paper's title or abstract.
    """

    criterion: str
    quote: str
    verified: bool


@dataclass(frozen=True)
class JudgedPaper:
    """A paper with an observable relevance decision and rationale."""

    paper: Paper
    relevance: RelevanceLevel
    rationale: str
    matched_criteria: tuple[str, ...] = ()
    evidence: tuple[EvidenceSpan, ...] = ()

    @property
    def verified_criteria(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(span.criterion for span in self.evidence if span.verified))


@dataclass(frozen=True)
class AgentResult:
    """Final paper-finder result and enough trace to explain stopping.

    The counters cover the whole run: model and provider calls measure cost, and
    the evidence counters cover every judged paper, not only the returned ones.
    """

    query: str
    papers: tuple[JudgedPaper, ...]
    iterations: int
    stop_reason: str
    evidence: tuple[str, ...]
    llm_calls: int = 0
    provider_calls: int = 0
    evidence_claims: int = 0
    evidence_verified: int = 0


@dataclass(frozen=True)
class AgentEvent:
    """A progress event emitted after one graph node finishes.

    ``stage`` is a graph node name or ``"result"`` for the final event, whose
    ``result`` field holds the complete AgentResult.
    """

    stage: str
    message: str
    data: dict[str, object]
    result: AgentResult | None = None
