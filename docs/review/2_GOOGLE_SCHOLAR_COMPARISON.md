# Google Scholar and a fair Find Papers comparison

## Purpose

This document provides the evidence for C1.1 and C1.3: what Google Scholar
publicly does, what should not be claimed, and how to compare it with Asta Find
Papers without using anecdotes or an unfair interface advantage.

## 1. What is publicly known

Google says Scholar indexes:

- journal and conference papers;
- theses and dissertations;
- academic books;
- preprints, abstracts, and technical reports;
- sources from publishers, professional societies, repositories, universities,
  and the broader web.

Google also documents crawler-based inclusion. The source should expose full text
or a complete abstract and use searchable, structurally identifiable PDFs
[Inclusion Guidelines](https://scholar.google.com/intl/en/scholar/inclusion.html).

For ranking, Google says it weighs:

- full text;
- publication venue;
- author;
- citation frequency;
- recency of citations.

Google does not publish weights, index size, recall, or a Scholar API
[About Google Scholar](https://scholar.google.com/intl/en/scholar/about.html).

Its documented search controls include:

- author and quoted-title search;
- advanced author/title/publication/date fields;
- relevance versus “Sort by date”;
- “Cited by” and “Related articles”;
- PDF/HTML, library, and “All versions” links;
- citation export and alerts.

[Google Scholar Search Help](https://scholar.google.com/intl/en/scholar/help.html).

Google documents bulk access as unavailable and limits displayed results to
1,000 for a search
[Google Scholar Search Help](https://scholar.google.com/intl/en/scholar/help.html).

## 2. Known strengths

### Broad web discovery

Scholar is designed around crawler-based coverage of open and subscription
scholarly sources. It can include reports, repositories, old pages, theses,
preprints, and niche university-hosted PDFs that may be absent from a smaller
selected backend.

This is a direct evidence-based hypothesis, not a measured comparison:
[Inclusion Guidelines](https://scholar.google.com/intl/en/scholar/inclusion.html).

### Known-item and citation discovery

Scholar directly supports title/author search and citation graph navigation.
An expert can start from a seed paper, inspect “Cited by”, then explore “Related
articles” or references
[Search Help](https://scholar.google.com/intl/en/scholar/help.html).

### Familiar human workflow

Scholar has an established interface for refining queries and opening complete
document versions. It is therefore a good baseline for expert-led search, not
only an automated single-query system.

## 3. Known weaknesses

### Opaque ranking

Google publishes only broad ranking signals. Weights and feature interactions
remain unknown, so Scholar cannot be decomposed or reproduced at source level.

### Citation and popularity bias

Because citation frequency and recency are explicit ranking signals, an older,
highly cited paper may outrank a less cited recent paper with similar topical
match. This is an inference from the published ranking formulation
[About Google Scholar](https://scholar.google.com/intl/en/scholar/about.html).

### Manual reformulation

Scholar provides basic and advanced fields but no visible query decomposition or
automated retrieval loop. Multi-constraint requests can require the user to
combine operators and reformulate queries.

This is an interface observation, not a demonstrated retrieval-quality result.

### Index and reproduction limits

Scholar results change as websites and crawls change. Google gives no bulk API,
cannot expose more than 1,000 results per query, and updates/corrects records
on its own crawl schedule
[Search Help](https://scholar.google.com/intl/en/scholar/help.html).

## 4. Fair comparison model

### Compare two tracks

1. **Single-shot track:** identical natural-language request, no reformulation.
2. **Expert track:** fixed time/interaction budget, allowing each system to be
   queried and explored through citation links.

This prevents Asta from receiving a hidden series of queries while Scholar
receives only one line.

### Fixed systems

Primary:

- Asta Find Papers;
- Google Scholar.

Controls:

- BM25 over a fixed corpus;
- dense retrieval over title/abstract;
- BM25+dense fusion;
- BM25+dense plus reranking;
- a direct public API baseline.

The control choices follow the two-stage retrieval evidence in BEIR
[BEIR](https://arxiv.org/abs/2104.08663).

### Query families

Pre-register at least 30 queries balanced across:

- broad semantic needs;
- navigational/known-paper needs;
- author/venue/year metadata;
- recent-paper constraints;
- interdisciplinary terminology;
- method-specific or exclusion constraints.

Use real information needs where possible. Freeze the set before viewing results.

### Independent judging

Do not judge relevance using either system.

Use:

- pooled top-k candidates from all systems;
- duplicate/version normalization;
- blinded, randomized paper-query pairs;
- at least two annotators;
- a 0–3 relevance rubric;
- explicit hard constraints;
- source evidence from abstract/full text;
- adjudication and inter-annotator agreement.

Suggested rubric:

- 3: directly satisfies the need and all hard constraints;
- 2: clearly useful but minor gap;
- 1: adjacent or incomplete;
- 0: irrelevant.

## 5. Metrics and records

Report:

- precision@5, @10, @20;
- recall@20 against the pooled relevant set;
- nDCG@10 and @20;
- MRR;
- hard-constraint pass rate;
- duplicate rate;
- evidence-faithfulness rate;
- time and number of interactions;
- returned result count;
- model/API cost for Find Papers;
- confidence intervals and query-level variance.

The same fixed corpus cutoff and date must apply to systems that support one.
Record Scholar's query, date, browser region, result options, and signed-in state.
Do not automate or bypass Scholar access controls.

## 6. Findings from the source/UI, but not yet a result

### Asta Find Papers

What is established:

- explicit query parsing and routing;
- hybrid dense/keyword/citation retrieval;
- bounded iterations and relevance stopping;
- final ranking and per-paper evidence.

What is not established:

- superior recall or precision to Scholar;
- real-world expert-level quality;
- evidence faithfulness;
- live-system stability.

Evidence:
[Asta core review](1_ASTA_FIND_PAPERS_REVIEW.md).

### Google Scholar

What is established:

- broad crawler-based scholarly coverage;
- citation-frequency, venue, author, and recency signals;
- title/author/field controls;
- citation and related-paper navigation;
- 1,000-result display limit and no bulk access.

What is not established:

- exact ranking quality for complex descriptions;
- recall for a fixed corpus;
- expert-time efficiency;
- exact web-coverage completeness.

## 7. Main comparison risks

- giving Asta one elaborate description and Scholar a single keyword;
- counting output count as relevance;
- using AstaBench scores as if they were a Find Papers-versus-Scholar result;
- letting system-generated explanations decide the gold label;
- comparing on a paper corpus that is unavailable to one system;
- evaluating live Scholar without recording date and options;
- ignoring cost and user time.
