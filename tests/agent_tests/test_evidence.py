import pytest

from src.agent.evidence import build_evidence, quote_is_verbatim
from src.agent.models import Paper

ABSTRACT = (
    "We propose Gated Sparse Attention (GSA) to improve training sta-bility. "
    "GSA matches sparse-only baselines while reaching 12-16x speedup at 128K context."
)


def paper():
    return Paper("1", "Gated Sparse Attention", ABSTRACT, 2026, "arxiv")


def test_verbatim_quotes_survive_case_spacing_and_hyphenation_differences():
    assert quote_is_verbatim("improve training stability", ABSTRACT)
    assert quote_is_verbatim("GSA   matches SPARSE-ONLY baselines", ABSTRACT)


def test_paraphrases_and_reordered_words_are_not_verified():
    assert not quote_is_verbatim("makes training more stable", ABSTRACT)
    assert not quote_is_verbatim("baselines sparse-only matches GSA", ABSTRACT)


def test_ellipsis_fragments_must_each_occur_and_tiny_quotes_are_rejected():
    assert quote_is_verbatim("propose Gated Sparse Attention ... 12-16x speedup", ABSTRACT)
    assert not quote_is_verbatim("propose Gated Sparse Attention ... 99x speedup", ABSTRACT)
    assert not quote_is_verbatim("GSA", ABSTRACT)


def test_build_evidence_verifies_quote_and_criterion_independently():
    spans = build_evidence(
        [
            {"criterion": "Efficiency", "quote": "12-16x speedup at 128K context"},
            {"criterion": "efficiency ", "quote": "invented claim about benchmarks"},
            {"criterion": "Not a planned criterion", "quote": "improve training stability"},
        ],
        paper(),
        ["Efficiency"],
    )

    assert [(s.criterion, s.verified) for s in spans] == [
        ("Efficiency", True),
        ("Efficiency", False),
        ("Not a planned criterion", False),
    ]


def test_missing_evidence_means_no_claims_and_malformed_evidence_raises():
    assert build_evidence(None, paper(), ["Efficiency"]) == ()
    with pytest.raises(ValueError, match="must be an array"):
        build_evidence("quote", paper(), [])
    with pytest.raises(ValueError, match="string 'criterion' and 'quote'"):
        build_evidence([{"criterion": "x"}], paper(), [])
