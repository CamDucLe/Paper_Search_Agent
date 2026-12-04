# State of the art: paper search and agentic literature discovery

## 1. Executive summary

Modern paper search is converging on a layered architecture:

1. a lexical or sparse retriever for exact terms and robustness, supported by
   BEIR's robust BM25 baseline ([BEIR](https://arxiv.org/abs/2104.08663));
2. dense/scientific representations for semantic vocabulary mismatch, as
   demonstrated by SciBERT and citation-informed SPECTER
   ([SciBERT](https://arxiv.org/abs/1903.10676);
   [SPECTER](https://arxiv.org/abs/2004.07180));
3. graph and citation signals, exemplified by SPECTER's citation-graph training
   ([SPECTER](https://arxiv.org/abs/2004.07180));
4. reranking for bounded candidates, which BEIR reports as accurate but
   computationally expensive on average ([BEIR](https://arxiv.org/abs/2104.08663));
5. LLM planning, query reformulation, reading, and citation selection, as
   implemented in PaSa ([PaSa](https://arxiv.org/abs/2501.10120));
6. evidence-aware presentation and controlled evaluation, emphasized by
   AstaBench's reproducible tools and confounder-aware protocol
   ([AstaBench](https://arxiv.org/abs/2510.21652)).

The strongest available evidence does **not** support replacing retrieval with a
language model. The robust design is hybrid: deterministic retrieval provides a
circumscribed, auditable candidate set; LLMs organize and interpret it. This is
an **inference** from BEIR's continued lexical/reranking results and PaSa/Asta's
tool-based designs, not a conclusion directly stated by all cited authors
([BEIR](https://arxiv.org/abs/2104.08663);
[PaSa](https://arxiv.org/abs/2501.10120);
[AstaBench](https://arxiv.org/abs/2510.21652)).

Google documents broad-web scholarly retrieval ([Scholar
About](https://scholar.google.com/intl/en/scholar/about.html)). The inspected
Asta source implements a controlled multi-stage tool pipeline
([Asta broad search](../../asta_repo/asta-paper-finder/agents/mabool/api/mabool/agents/complex_search/broad_search.py#L102)).
The statement that the frontier is improved coverage, grounding, efficiency,
and evaluation is this review's synthesis of BEIR, PaSa, and AstaBench, not a
direct quotation.

## 2. Scientific retrieval foundations

### 2.1 Lexical search remains a strong baseline

**BEIR** evaluates retrieval architectures across 18 heterogeneous datasets,
including scientific sets such as SciFact and SCIDOCS. It reports that BM25 is a
robust zero-shot baseline, while reranking and late-interaction approaches often
obtain the best average accuracy at much higher compute cost. Dense and sparse
models are efficient but often generalize less reliably.

Thakur et al., 2021, [BEIR](https://arxiv.org/abs/2104.08663).

**Implication.** Any Part 2 system should retain BM25 or an equivalent lexical
channel and benchmark it. A purely dense or LLM-based solution can look
sophisticated while losing exact names, equations, acronyms, and rare phrases.

### 2.2 Scientific text and document representations

**SciBERT** pretrains BERT on a multi-domain scientific corpus and improves
scientific NLP tasks. It demonstrates the value of domain-specific language
representations.

Beltagy et al., 2019, [SciBERT](https://arxiv.org/abs/1903.10676).

**SPECTER** learns document representations from citation-graph relationships,
not just within-document language. It is effective for document-level
classification, recommendation, and related-paper retrieval, and introduces the
SciDocs evaluation suite.

Cohan et al., 2020, [SPECTER](https://arxiv.org/abs/2004.07180).

These methods solve related but distinct problems:

- SciBERT is a scientific text encoder.
- SPECTER is a citation-informed document embedding.
- neither alone is a complete paper-search agent.

### 2.3 Open scholarly graphs and reproducible candidate pools

**OpenAlex** is an open scholarly graph intended to replace Microsoft Academic
Graph. At publication, it reported metadata for 209 million works, authors,
venues, institutions, concepts, and related entities through a GUI, data dump,
and API.

Priem et al., 2022, [OpenAlex](https://arxiv.org/abs/2205.01833).

OpenAlex, Semantic Scholar, arXiv, and Crossref-like scholarly sources have
different purposes. For evaluation, the key advantage is reproducibility: a
candidate pool and cutoff can be named, while a Google Scholar index cannot be
fully frozen or exported.

### 2.4 Retrieve, rerank, then read

A candidate hybrid stack consistent with the preceding literature is:

- sparse retrieval to obtain exact-term candidates;
- dense retrieval to cover paraphrases;
- reciprocal-rank or weighted fusion to combine channels;
- a cross-encoder/reranker to score the candidate set;
- full-text or long-context reading only for shortlisted papers.

**Design inference.** This stack limits expensive reranking/reading to a bounded
candidate list. BEIR reports that reranking and late-interaction systems achieve
strong average zero-shot performance at high computational cost, which supports
reporting accuracy together with efficiency
([BEIR](https://arxiv.org/abs/2104.08663)).

## 3. Agentic scholarly search

### 3.1 What "agentic" should mean

The following is an operational definition for this project, not a quotation
from a cited standard. A paper finder is called agentic here when its sequence
of actions can change in response to observations:

- infer task type and hidden constraints;
- choose among exact, lexical, semantic, author, and citation tools;
- rewrite or split queries;
- inspect candidate metadata;
- read abstracts/full text;
- expand citation neighborhoods;
- reject duplicates or off-constraint results;
- decide when additional retrieval is unlikely to help;
- expose evidence and uncertainty.

Asta's public implementation is a useful boundary case under that definition:
the control flow and limits are explicit, while LLM subroutines perform local
planning and relevance decisions
([query
analyzer](../../asta_repo/asta-paper-finder/agents/mabool/api/mabool/agents/query_analyzer/query_analyzer.py#L100);
[bounded
loop](../../asta_repo/asta-paper-finder/agents/mabool/api/mabool/agents/complex_search/broad_search.py#L198)).
PaSa is more policy-oriented because it autonomously selects a series of search,
reading, and reference-selection actions according to its published abstract
([PaSa](https://arxiv.org/abs/2501.10120)).

### 3.2 PaSa

**PaSa** is an LLM paper-search agent that can invoke search tools, read papers,
and select cited works. It is optimized with reinforcement learning on
AutoScholarQuery, a synthetic corpus containing 35,000 queries, and evaluated on
RealScholarQuery real-world questions.

The paper reports large recall gains against Google/Scholar and prompting
baselines in its evaluated AI-domain queries. It also compares a learned 7B
agent with a GPT-4o prompting version.

He et al., 2025, [PaSa](https://arxiv.org/abs/2501.10120).

**Important caveats when citing the result**

- the dataset and reported task are centered on top AI conference papers;
- Google and Scholar are converted into baselines by the authors;
- a service and interaction baseline can differ from an expert Scholar user;
- reported results are not direct proof of equal-cost, cross-disciplinary
  superiority.

**Inference.** PaSa supports evaluating search agents as policies over tools and
learning search/read/citation behavior, rather than relying only on prompting
([PaSa](https://arxiv.org/abs/2501.10120)).

### 3.3 AstaBench

**AstaBench** is the most directly relevant benchmark for this project. It
contains 2,400+ problems across the scientific workflow, production-grade
search tools, a standardized agent interface, and broad baselines. The paper
explicitly argues for controlling tool access and model cost, reporting
confounders, and measuring realistic research outcomes.

Its evaluation of 57 agents across 22 classes concludes that AI remains far from
solving broad scientific research assistance.

Bragg et al., 2026,
[AstaBench](https://arxiv.org/abs/2510.21652).

Within this project, the relevant PaperFindingBench detail is deeper in the
repository:

- semantic, metadata, and navigational requests;
- exact Corpus-ID evaluation and LLM-graded semantic criteria;
- a fixed temporal cutoff;
- recall/F1/nDCG-style metrics;
- controlled tools and output schema.

See [the local Asta implementation review](ASTA_FIND_PAPERS_REVIEW.md).

## 4. Positioning Asta and Google Scholar

| Capability | Google Scholar | Asta Find Papers | Evidence |
|---|---|---|---|
| Source discovery | Crawler-based discovery across diverse publishers, repositories and websites | The snapshot uses specific Semantic Scholar/Vespa/open-nora integrations | [Scholar inclusion](https://scholar.google.com/intl/en/scholar/inclusion.html); [Asta fetcher](../../asta_repo/asta-paper-finder/libs/dcollection/ai2i/dcollection/fetchers/s2.py#L63) |
| Long-request processing | Basic and advanced query controls are documented; production NLP details are not published | LLM decomposition, specification extraction and routed workflows are implemented | [Scholar Search Help](https://scholar.google.com/intl/en/scholar/help.html); [Asta analyzer](../../asta_repo/asta-paper-finder/agents/mabool/api/mabool/agents/query_analyzer/query_analyzer.py#L100) |
| Citation discovery | "Cited by" and "Related articles" are user-visible controls | Citing-paper and graph/snowball channels are implemented | [Scholar Search Help](https://scholar.google.com/intl/en/scholar/help.html); [Asta S2](../../asta_repo/asta-paper-finder/libs/dcollection/ai2i/dcollection/fetchers/s2.py#L176) |
| Evidence | Search result/snippet and external paper access are documented | The observed UI shows per-paper rationale; source fidelity is not mechanically proven here | [Scholar Help](https://scholar.google.com/intl/en/scholar/help.html); [Asta observation](try_out_Find_Papers/try_2.png) |
| Reproducibility | No bulk access; maximum 1,000 displayed results for a search | Benchmark schema uses stable Corpus IDs and a fixed cutoff | [Scholar Help](https://scholar.google.com/intl/en/scholar/help.html); [Asta schema](../../asta_repo/asta-bench/astabench/evals/paper_finder/datamodel.py#L47) |
| Evaluation | Google does not publish a benchmark protocol for Scholar in its cited product pages | AstaBench supplies controlled tasks, tools and confounder-aware evaluation | [Scholar ranking page](https://scholar.google.com/intl/en/scholar/about.html); [AstaBench](https://arxiv.org/abs/2510.21652) |

**Evidence-bounded conclusion.** Asta's inspected source adds query planning,
hybrid retrieval, relevance filtering and evidence-oriented output over selected
tools ([Asta
pipeline](../../asta_repo/asta-paper-finder/agents/mabool/api/mabool/agents/complex_search/broad_search.py#L102)).
Google Scholar documents a broad crawler-based source model, citation traversal,
and a ranking formulation that uses full text, venue, author and citations
([Scholar](https://scholar.google.com/intl/en/scholar/about.html)). Any stronger
claim of which system is "better" requires the matched, independently judged
experiment in [Google Scholar and the comparison
method](GOOGLE_SCHOLAR_COMPARISON.md).

## 5. State-of-the-art gaps relevant to Part 3

### 5.1 Verifiable evidence

The AstaBench grader visibly consumes submitted `markdown_evidence`, but the
inspected implementation does not establish an exact source-text authenticity
check ([grader](../../asta_repo/asta-bench/astabench/evals/paper_finder/eval.py#L51)).

It is therefore reasonable to evaluate, rather than assume, quote correctness,
provenance, and entailment. A proposed innovation is to verify every displayed
reason against retrieved paper text and abstain or downgrade unverified results.

### 5.2 Coverage and uncertainty

Google does not expose an exportable completeness estimate in the cited bulk
access help, and the observed Asta cards do not show an explicit missed-coverage
estimate ([Scholar
Help](https://scholar.google.com/intl/en/scholar/help.html);
[Asta observation](try_out_Find_Papers/try_2.png)). A proposed capability
could estimate uncertainty from:

- disagreement across Semantic Scholar, OpenAlex, and arXiv;
- vocabulary/domain coverage;
- citation and metadata completeness;
- query-route confidence;
- stopping-policy gain saturation.

### 5.3 Budget-aware adaptive search

The system should decide whether another rewrite, graph hop, or reranking call is
worth its cost. This can be benchmarked as Pareto frontier quality against time,
tokens, and API calls rather than by recall alone.

### 5.4 Domain adaptation

A generic semantic retriever may not understand field-specific terminology or
method constraints. A route-aware agent could use different query expansions,
metadata, and evidence extractors for biomedicine, HCI, economics, or physics.

### 5.5 Diversity without sacrificing relevance

**Hypothesis.** If repeated items from the same method or citation community
dominate top-k, a novelty/diversity-aware reranker could improve coverage. This
must be measured; the current evidence does not establish the prevalence of that
failure.

### 5.6 Expert feedback

**Proposed interaction.** Lightweight feedback such as "too broad", "not this
method", or "I need replication papers" could update the structured constraints
already used by Asta's query analyzer, instead of requiring a completely fresh
search ([Asta
analyzer](../../asta_repo/asta-paper-finder/agents/mabool/api/mabool/agents/query_analyzer/query_analyzer.py#L100)).

## 6. Recommendations for this project's agent

Items below are **engineering recommendations inferred from** the cited
literature and source inspection, not claims that the cited papers proved each
implementation detail:

1. **Start with a reproducible hybrid baseline.** Use BM25 plus dense semantic
   search and reciprocal-rank fusion over a dated scholarly corpus; BEIR
   supports lexical baselines and task-dependent model selection
   ([BEIR](https://arxiv.org/abs/2104.08663)).
2. **Rerank a bounded candidate set.** Avoid sending hundreds of papers directly
   to an LLM; BEIR reports strong reranking performance together with high
   computational cost, motivating selective candidate reranking
   ([BEIR](https://arxiv.org/abs/2104.08663)).
3. **Read selectively.** First use title/abstract and metadata; fetch full text
   only for finalists or ambiguous evidence, following the retrieve-before-read
   pattern demonstrated by PaSa's tool-based reading decisions
   ([PaSa](https://arxiv.org/abs/2501.10120)).
4. **Represent intent structurally.** Preserve topic, methodology, population,
   date, venue, exclusions, and desired evidence as typed constraints; this
   mirrors Asta's structured query specification path
   ([Asta
   analyzer](../../asta_repo/asta-paper-finder/agents/mabool/api/mabool/agents/query_analyzer/query_analyzer.py#L100)).
5. **Use citation expansion conditionally.** Compare citations, references, and
   author or citation-graph neighbors against query-rewrite gain; SPECTER
   demonstrates a citation-graph signal for document relatedness
   ([SPECTER](https://arxiv.org/abs/2004.07180)).
6. **Require grounding.** Every rationale should link to paper text and pass a
   verification check; this targets the benchmark's evidence instruction
   rather than assuming current mechanical enforcement
   ([Asta task](../../asta_repo/asta-bench/astabench/evals/paper_finder/task.py#L42)).
7. **Report abstention and gaps.** Do not turn sparse evidence into a confident
   recommendation; the inspected AstaBench scorer depends on evidence supplied
   for each result, so unsupported evidence can directly affect the judgement
   ([Asta
   grader](../../asta_repo/asta-bench/astabench/evals/paper_finder/eval.py#L51)).
8. **Evaluate as a policy.** Log each action, tool result, token use, latency,
   and stopping reason, consistent with AstaBench's emphasis on cost and tool
   confounders ([AstaBench](https://arxiv.org/abs/2510.21652)).
9. **Measure against strong simple baselines.** BM25 and BM25+dense+rerank must be
   included before claiming an agentic gain; BEIR establishes that BM25 is a
   robust baseline ([BEIR](https://arxiv.org/abs/2104.08663)).
10. **Use AstaBench patterns, not AstaBench as an oracle.** Reuse task taxonomy,
    schema discipline, and confounder reporting; build an independent expert
    judgement layer for this project's questions. This follows the benchmark's
    controlled-tools protocol and its own warning that task/agent confounders
    matter ([AstaBench](https://arxiv.org/abs/2510.21652)).

## 7. A proposed Part 3 innovation

The highest-value candidate is **claim-grounded, source-verified paper search**:

1. Retrieve and rerank papers.
2. Generate criterion-level reasons using paper text.
3. Quote a minimal source span for each reason.
4. Run a separate verifier that checks entailment and exact quote support.
5. Hide, mark, or lower-rank results whose reason cannot be verified.
6. Display a coverage and evidence-confidence summary.

Why it is a testable innovation hypothesis:

- It targets the evidence-authenticity gap identified in the inspected AstaBench
  scorer ([grader](../../asta_repo/asta-bench/astabench/evals/paper_finder/eval.py#L51)).
- Its claim can be tested by quote/source matching, expert faithfulness
  judgement, and result ablations.
- Its usefulness is not presumed: precision, recall, latency, and abstention rate
  must be compared against unverified rationales.

The ablation should compare:

- retrieval only;
- retrieval + rationale generation;
- retrieval + generated rationale + source verifier;
- full system + verified uncertainty display.

## 8. Bibliography

- Beltagy, I., Lo, K., & Cohan, A. (2019). *SciBERT: A Pretrained Language
  Model for Scientific Text*. EMNLP 2019.
  [arXiv:1903.10676](https://arxiv.org/abs/1903.10676).
- Bragg, J. et al. (2026). *AstaBench: Rigorous Benchmarking of AI Agents with
  a Scientific Research Suite*. ICLR 2026.
  [arXiv:2510.21652](https://arxiv.org/abs/2510.21652).
- Cohan, A. et al. (2020). *SPECTER: Document-level Representation Learning
  using Citation-informed Transformers*. ACL 2020.
  [arXiv:2004.07180](https://arxiv.org/abs/2004.07180).
- He, Y. et al. (2025). *PaSa: An LLM Agent for Comprehensive Academic Paper
  Search*. [arXiv:2501.10120](https://arxiv.org/abs/2501.10120).
- Priem, J., Piwowar, H., & Orr, R. (2022). *OpenAlex: A fully-open index of
  scholarly works, authors, venues, institutions, and concepts*.
  [arXiv:2205.01833](https://arxiv.org/abs/2205.01833).
- Thakur, N. et al. (2021). *BEIR: A Heterogeneous Benchmark for Zero-shot
  Evaluation of Information Retrieval Models*. NeurIPS 2021 Datasets and
  Benchmarks. [arXiv:2104.08663](https://arxiv.org/abs/2104.08663).
- Google. *About Google Scholar*.
  [Official page](https://scholar.google.com/intl/en/scholar/about.html).
- Google. *Google Scholar Inclusion Guidelines*.
  [Official page](https://scholar.google.com/intl/en/scholar/inclusion.html).

