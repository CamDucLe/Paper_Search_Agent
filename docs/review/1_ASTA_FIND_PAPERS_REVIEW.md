# Asta Find Papers: core search pipeline and evaluation evidence

## Purpose

This document answers C1.2 and C1.3 for Asta Find Papers: how the service
searches papers, what evidence exists in the source and UI, and which findings
matter for designing an analogous system.

It separates:

- **code evidence**: implemented in the local source;
- **product evidence**: visible in the recorded UI;
- **benchmark evidence**: reported by AstaBench;
- **inference**: our interpretation, explicitly labelled.

The open-source repository is a backend snapshot. The live product adds surfaces
and behavior that are not reproduced by the snapshot
[README.md](../../asta_repo/asta-paper-finder/README.md#L15).

## 1. System in one view

Asta Find Papers receives a natural-language description, turns it into
structured search intent, routes it to a specialized strategy, retrieves papers
through several candidate channels, judges relevance, and ranks the result.

```mermaid
flowchart TD
    Q["Natural-language paper request"] --> PLAN["Query planning<br/>Extract content, criteria, author, venue, year"]
    PLAN --> ROUTE{"Select retrieval route"}

    ROUTE -->|"Specific metadata/title"| EXACT["Exact or metadata lookup"]
    ROUTE -->|"Broad description"| DEPTH{"Search depth"}
    DEPTH -->|"Fast"| FAST["Fast broad search"]
    DEPTH -->|"Diligent"| I1["Iteration 1"]

    I1 --> PRIMARY["Primary candidate sources<br/>run concurrently"]
    PRIMARY --> DENSE["Dense retrieval"]
    PRIMARY --> KEYWORD["Keyword retrieval"]
    PRIMARY --> CITE["Citation search"]
    PRIMARY --> LLM["LLM paper suggestions"]

    DENSE --> MERGE["Merge and deduplicate"]
    KEYWORD --> MERGE
    CITE --> MERGE
    LLM --> MERGE

    MERGE --> SNOW["Citation snowballing"]
    SNOW --> JUDGE["LLM relevance judgement"]
    JUDGE --> QUOTA{"Enough highly relevant<br/>papers or short-circuit?"}
    QUOTA -->|"Yes"| FILTER["Constraint filtering"]
    QUOTA -->|"No"| I2["Iteration 2"]

    I2 --> I2MERGE["Dense retrieval + snowball"]
    I2MERGE --> I2JUDGE["Relevance judgement"]
    I2JUDGE --> FILTER

    FILTER --> KEEP["Relevant papers only"]
    KEEP --> RANK["Sort by relevance, recency,<br/>centrality, and criteria"]
    RANK --> EVID["Attach evidence and explanation"]
    EVID --> OUT["Ranked paper list"]

    EXACT --> RANK
    FAST --> RANK
```

Direct implementation evidence:

- query routing and structured specification
  [query_analyzer.py](../../asta_repo/asta-paper-finder/agents/mabool/api/mabool/agents/query_analyzer/query_analyzer.py#L209);
- fast/diligent dispatch
  [paper_finder_agent.py](../../asta_repo/asta-paper-finder/agents/mabool/api/mabool/agents/paper_finder/paper_finder_agent.py#L263);
- broad-search loop
  [broad_search.py](../../asta_repo/asta-paper-finder/agents/mabool/api/mabool/agents/complex_search/broad_search.py#L102);
- final sorting and response formatting
  [paper_finder_agent.py](../../asta_repo/asta-paper-finder/agents/mabool/api/mabool/agents/paper_finder/paper_finder_agent.py#L490).

## 2. Core retrieval stages

### 2.1 Query planning

The analyzer uses LLM extraction to identify:

- the central content of the request;
- relevance criteria;
- author, venue, year, and domain constraints;
- whether a request is broad or specific;
- recent-first/central-first preferences.

It routes requests to author, metadata-only, broad-description,
specific-name, or specific-title strategies. A specific title that cannot be
resolved can fall back to broad-description search
[query_analyzer.py](../../asta_repo/asta-paper-finder/agents/mabool/api/mabool/agents/query_analyzer/query_analyzer.py#L209).

**Design implication:** keep intent parsing separate from retrieval. The
same query may require exact metadata handling or semantic recall, and should
not be sent to one undifferentiated query engine.

### 2.2 Candidate retrieval

Deep/broad search combines:

1. **dense retrieval** by reformulating the query into several semantic queries;
2. **keyword retrieval** for lexical and exact-term matches;
3. **LLM paper suggestions**;
4. **citation retrieval** when a known seed paper or suitable citation context
   exists;
5. **snowball expansion** across references and/or citing papers.

These sources run in parallel, then their document collections are merged
[broad_search.py](../../asta_repo/asta-paper-finder/agents/mabool/api/mabool/agents/complex_search/broad_search.py#L130).

Dense retrieval is configured to use five initial formulations and 250 results
per formulation
[config.toml](../../asta_repo/asta-paper-finder/agents/mabool/api/conf/config.toml#L30).
The broad pipeline is capped at two iterations
[broad_search.py](../../asta_repo/asta-paper-finder/agents/mabool/api/mabool/agents/complex_search/broad_search.py#L102).

**Design implication:** Asta is hybrid rather than “an LLM doing search.”
Dense, lexical, suggestions, and citation graph channels provide different
coverage and should be implemented as independent, measurable components.

### 2.3 Merge, relevance judgement, and stopping

After each source returns, `DC.merge` combines the candidate sets. The system
adds a relevance-judgement field and computes a quota. It can stop when enough
highly relevant documents have accumulated
[broad_search.py](../../asta_repo/asta-paper-finder/agents/mabool/api/mabool/agents/complex_search/broad_search.py#L198).

After the retrieval loop, the system:

- removes irrelevant documents;
- applies year and venue constraints;
- fills missing metadata;
- sorts with relevance and extracted preferences;
- attaches response text/evidence.

This makes the core ranking problem a **bounded retrieve-judge-filter-sort**
loop rather than a single vector search.

### 2.4 Search backends

The public snapshot integrates Semantic Scholar for paper search, title
resolution, author papers, and citing papers
[s2.py](../../asta_repo/asta-paper-finder/libs/dcollection/ai2i/dcollection/fetchers/s2.py#L63).
It also uses a Vespa dense index and a named anchor dataset
[anchor_docs.py](../../asta_repo/asta-paper-finder/agents/mabool/api/mabool/agents/paper_finder/anchor_docs.py#L28).

**Inference:** recall is bounded by these providers and indices. The repository
cannot establish that every Scholar result or every published paper is
retrievable.

## 3. Product evidence from the recorded UI

The supplied session shows:

- Standard versus Deep Search;
- progress for intent analysis and criteria interpretation;
- a 72-paper result set for “Transformer for remote sensing”;
- relevance evidence, and year/venue/author filters
  [try_out result](try_out_Find_Papers/try_1.png);
- paper-specific evidence and external paper links
  [try_out evidence](try_out_Find_Papers/try_2.png).

These observations establish visible UX and interaction behavior only. One
query, one output count, and no independent relevance judging do not establish
precision, recall, or superiority.

## 4. AstaBench PaperFindingBench

PaperFindingBench mixes:

- **navigational**: identify a known paper;
- **metadata**: paper sets defined by author, venue, year, or other criteria;
- **semantic**: papers matching a research description.

The benchmark reports 48 navigational, 43 metadata, and 242 semantic queries
[README.md](../../asta_repo/asta-bench/astabench/evals/paper_finder/README.md#L47).
Families are mixed and not labelled for the agent
[README.md](../../asta_repo/asta-bench/astabench/evals/paper_finder/README.md#L47).

### 4.1 Dataset and ground truth

Navigational and metadata gold sets are treated as known and complete. Metadata
gold sets are produced through API queries and associated code
[dataset description](../../asta_repo/asta-bench/astabench/evals/paper_finder/README.md#L63).

Semantic gold sets are partial. They contain small good/bad sets and weighted
criteria generated by an LLM, with a subset manually reviewed
[dataset description](../../asta_repo/asta-bench/astabench/evals/paper_finder/README.md#L63).

Each output item has a Semantic Scholar Corpus ID and extracted evidence
[datamodel.py](../../asta_repo/asta-bench/astabench/evals/paper_finder/datamodel.py#L47).

### 4.2 Metrics

- Exact navigational/metadata tasks: F1 over the returned Corpus-ID set.
- LitQA2-style search: recall@30.
- Semantic tasks: LLM relevance grades for criteria; estimated recall@estimated
  set size and nDCG, combined as a harmonic mean.

Scoring details
[task.py](../../asta_repo/asta-bench/astabench/evals/paper_finder/task.py#L113);
[eval.py](../../asta_repo/asta-bench/astabench/evals/paper_finder/eval.py#L173).

The benchmark also fixes a corpus cutoff and limits scoring to 250 results
[paper_finder_utils.py](../../asta_repo/asta-bench/astabench/evals/paper_finder/paper_finder_utils.py#L94).

### 4.3 Strengths and limitations

**Useful strengths**

- mixes semantic, metadata, and known-paper search;
- uses stable Corpus IDs;
- evaluates exact-ID tasks without relying only on an LLM judge;
- fixes time coverage and controlled tools;
- reports cost as a research-agent confounder in the broader AstaBench paper
  [AstaBench arXiv](https://arxiv.org/abs/2510.21652).

**Important limitations**

- semantic recall is estimated, not definitive;
- estimated relevant-set size depends on lenient runs of an internal agent;
- criteria and relevance judgements use LLMs;
- only around one fifth of criteria are manually reviewed;
- the 250-result cap limits measured recall;
- submitted evidence is judged, but source-text authenticity is not visibly
  checked by the benchmark implementation
  [relevance.py](../../asta_repo/asta-bench/astabench/evals/paper_finder/relevance.py#L54).

## 5. Findings relevant to building the system

### What to adopt

1. Parse intent and constraints before retrieval.
2. Keep sparse and dense retrieval channels separate.
3. Add citation expansion only as a candidate channel.
4. Merge by stable paper identity.
5. Judge/verify relevance before final sorting.
6. Stop retrieval based on an explicit relevance quota.
7. Return evidence alongside each paper.
8. Evaluate exact metadata, semantic, and navigational query families separately.

### What not to overclaim

- “Agentic” does not mean unrestricted autonomous search: the source pipeline is
  structured and bounded.
- High output count is not retrieval quality.
- AstaBench semantic scores are useful for ranking, but estimated recall and
  LLM grading require uncertainty.
- Live UI behavior is not fully reproduced by the open-source snapshot.

### Main gaps

- source-verifiable evidence;
- calibrated or index-aware coverage uncertainty;
- cost-aware stopping;
- independent expert relevance judgments;
- cross-index reconciliation;
- diversity across methods and citation communities.
