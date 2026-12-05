from __future__ import annotations

import re
from collections.abc import Sequence

from src.agent.models import EvidenceSpan, Paper

MIN_QUOTE_CHARS = 12
_ELLIPSIS = re.compile(r"\.{3}|…")


def squash(text: str) -> str:
    """Case-fold and drop everything but letters and digits.

    Spacing, punctuation and hyphenation vary between provider feeds and model
    output (for example a line-break hyphen in "sta-bility"), so verbatim
    comparison ignores them while still requiring the same words in the same order.
    """
    return re.sub(r"[\W_]+", "", text.casefold())


def quote_is_verbatim(quote: str, source_text: str) -> bool:
    """Whether every fragment of ``quote`` occurs in ``source_text``.

    A quote may use an ellipsis to skip text; each fragment must then occur on its
    own. Quotes shorter than ``MIN_QUOTE_CHARS`` letters and digits are rejected
    because a few common words match almost any abstract.
    """
    fragments = [squash(part) for part in _ELLIPSIS.split(quote)]
    fragments = [part for part in fragments if part]
    if sum(len(part) for part in fragments) < MIN_QUOTE_CHARS:
        return False
    haystack = squash(source_text)
    return all(part in haystack for part in fragments)


def build_evidence(
    rows: object, paper: Paper, criteria: Sequence[str]
) -> tuple[EvidenceSpan, ...]:
    """Check the model's cited quotes for one paper against its own text.

    ``verified`` requires the criterion to be one of the planned criteria and the
    quote to occur in the paper's title or abstract. Malformed rows raise rather
    than being skipped; an absent ``evidence`` field means no claims.
    """
    if rows is None:
        return ()
    if not isinstance(rows, list):
        raise ValueError("Gemini 'evidence' must be an array.")
    canonical = {criterion.casefold().strip(): criterion for criterion in criteria}
    source_text = f"{paper.title} {paper.abstract}"
    spans = []
    for row in rows:
        if (
            not isinstance(row, dict)
            or not isinstance(row.get("criterion"), str)
            or not isinstance(row.get("quote"), str)
        ):
            raise ValueError("Each evidence item needs string 'criterion' and 'quote'.")
        criterion = canonical.get(row["criterion"].casefold().strip())
        spans.append(
            EvidenceSpan(
                criterion=criterion or row["criterion"].strip(),
                quote=row["quote"].strip(),
                verified=criterion is not None and quote_is_verbatim(row["quote"], source_text),
            )
        )
    return tuple(spans)
