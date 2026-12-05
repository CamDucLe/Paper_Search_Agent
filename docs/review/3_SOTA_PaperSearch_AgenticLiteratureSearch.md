# State of the art: paper search and agentic literature discovery

## 1. Executive summary

Modern paper search is converging on a layered architecture:

1. a lexical or sparse retriever for exact terms and robustness, supported by
   BEIR's robust BM25 baseline ([BEIR](https://arxiv.org/abs/2104.08663));
2. dense/scientific representations for semantic vocabulary mismatch, as
   demonstrated by SciBERT and citation-informed SPECTER
   ([SciBERT](https://arxiv.org/abs/1903.10676);
   [SPECTER](https://arxiv.org/abs/2004.07180));
3. graph and citation signals for discovery and document relatedness, used by
   SPECTER and by recent search agents ([SPECTER](https://arxiv.org/abs/2004.07180);
   [PaSa](https://arxiv.org/abs/2501.10120));
4. bounded, hybrid retrieval and reranking, now also integrated into
   knowledge-graph and operator-based scholarly systems such as AgenticScholar
   ([AgenticScholar](https://doi.org/10.1145/3802008));
5. adaptive, multi-step policies and editable search workflows, explored by
   PaSa, PaperScout, and PAPER PILOT
   ([PaSa](https://arxiv.org/abs/2501.10120);
   [PaperScout](https://arxiv.org/abs/2601.10029);
   [PAPER PILOT](https://arxiv.org/abs/2607.00597));
6. evidence-linked candidate verification, exemplified by WisPaper's
   query-decomposition and checklist workflow
   ([WisPaper](https://arxiv.org/abs/2512.06879));
7. more diagnostic evaluation: ScholarQuest tests varied research intents,
   while AutoResearchBench tests full-text identification and comprehensive
   discovery ([ScholarQuest](https://arxiv.org/abs/2606.20235);
   [AutoResearchBench](https://arxiv.org/abs/2604.25256)).

The strongest available evidence does **not** support replacing retrieval with a
language model. Recent systems still rely on retrieval tools, bounded candidate
pools, citation expansion, and/or explicit evidence checks; the agent contributes
planning, adaptation, and interpretation around those mechanisms. This is an
**inference** from the combined retrieval and agent literature, not a conclusion
directly stated by every cited author
([BEIR](https://arxiv.org/abs/2104.08663);
[PaSa](https://arxiv.org/abs/2501.10120);
[PaperScout](https://arxiv.org/abs/2601.10029);
[WisPaper](https://arxiv.org/abs/2512.06879);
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

### 2.5 Recent systems and benchmarks

Recent work extends the retrieval foundations above in several distinct
directions. **AgenticScholar** combines a scholarly knowledge graph, hybrid
query planning, and composable DAG operators; its search operator uses BM25 for
metadata constraints, dense retrieval for semantic intent, and an LLM reranker.
It broadens the objective from finding papers to executing retrieval, synthesis,
and discovery workflows ([AgenticScholar](https://doi.org/10.1145/3802008)).
**PaperScout** models search as sequential decisions and introduces
sequence-level policy optimization (PSPO) to align training feedback with
complete tool interactions; its main contribution is agent-policy optimization,
not a replacement for the retrieval backend
([PaperScout](https://arxiv.org/abs/2601.10029)). **PAPER PILOT** makes the
workflow an editable DAG and uses clarification and user feedback to update
search operations, while **WisPaper** decomposes intent into search queries and
verifies candidates against an evidence-linked checklist
([PAPER PILOT](https://arxiv.org/abs/2607.00597);
[WisPaper](https://arxiv.org/abs/2512.06879)). These designs treat interaction,
workflow control, and grounding as separate problems rather than assuming a
stronger embedding alone will solve complex search.

Recent benchmarks also reveal limitations that classical ranking metrics can
miss. **ScholarQuest** evaluates 1,111 computer-science queries across
method-oriented, setting-anchored, scope-controlled, and comparison-based
intents in a shared literature environment. Its best agentic system reports
0.312 Recall@100, compared with 0.212 for its strongest non-agentic baseline;
scope control remains difficult and greater token use does not reliably improve
recall ([ScholarQuest](https://arxiv.org/abs/2606.20235)). **AutoResearchBench**
uses full text from more than three million arXiv papers and separates
identifying a specific target paper (Deep Research) from collecting a complete
set (Wide Research). The best reported results are 9.39\% accuracy and 9.31\%
IoU respectively, indicating that scientific reasoning and comprehensive
discovery remain difficult even for strong general agents
([AutoResearchBench](https://arxiv.org/abs/2604.25256)). These scores come from
different tasks and are not directly comparable to one another or to AstaBench.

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

## Paper summaries from `papers_SOTA`

The quantitative results below are reported by the papers on their respective
benchmarks. They should not be compared directly when query sets, corpora, or
metrics differ.

### PaSa: An LLM Agent for Comprehensive Academic Paper Search

[PDF](papers_SOTA/PaSa.pdf) · [arXiv:2501.10120](https://arxiv.org/abs/2501.10120)

- **Method:** PaSa separates search into a Crawler and a Selector. The Crawler
  rewrites queries, searches for and reads papers, and expands through citations;
  the Selector evaluates each paper against the request. The Crawler is trained
  with reinforcement learning on AutoScholarQuery, a synthetic dataset derived
  from papers at leading AI conferences. RealScholarQuery, containing 50
  real-world queries, is used to assess generalization.
- **Conclusion:** The authors report that PaSa-7B outperforms the evaluated
  baselines, including Google paired with GPT-4o, in recall on both test sets.
  Ablations show a substantial recall drop when citation expansion is removed.
  The results primarily reflect AI-focused queries and the paper's evaluation
  setup.

### PaperScout: An Autonomous Agent for Academic Paper Search with Process-Aware Sequence-Level Policy Optimization

[PDF](papers_SOTA/PaperScout.pdf) · [arXiv:2601.10029](https://arxiv.org/abs/2601.10029)

- **Method:** PaperScout models paper search as a POMDP: the agent maintains a
  paper pool and adaptively decides when to use Search or Expand. It proposes
  PSPO, which optimizes the policy at the level of complete interactions rather
  than assigning sparse rewards to individual tokens, aiming to reduce noisy
  credit assignment in multi-step trajectories.
- **Conclusion:** Synthetic and real-world experiments show that PaperScout
  trained with PSPO improves recall and relevance over the evaluated retrieval
  and RL baselines. The authors note that the current evaluation focuses
  primarily on computer science and publicly accessible papers.

### PAPER PILOT: Multi-Turn Agentic Scientific Literature Search via Workflow Induction

[PDF](papers_SOTA/Multi-Turn-Agentic-Scientific-Literature-Search.pdf) ·
[arXiv:2607.00597](https://arxiv.org/abs/2607.00597)

- **Method:** Given an anchor paper and a query, the agent constructs an
  executable workflow DAG containing keyword search, citation expansion,
  filtering, scoring, reranking, and evidence extraction. It asks clarifying
  questions and uses the responses to revise both the query and workflow. The
  model is trained through supervised workflow imitation and preference
  optimization over controlled workflow corruptions.
- **Conclusion:** In the paper's evaluation, PAPER PILOT-9B improves retrieval
  metrics over the baseline Qwen3.5-9B toolset agent in the multi-turn setting,
  while reducing workflow execution errors from 9.5% to 0%. The results support
  explicit, editable workflows as a way to incorporate user feedback into search.

### WisPaper: Your AI Scholar Search Engine

[PDF](papers_SOTA/WisPaper.pdf) · [arXiv:2512.06879](https://arxiv.org/abs/2512.06879)

- **Method:** Deep Search decomposes a query into multiple search queries and a
  verification checklist, both of which users can edit. The system checks each
  candidate against the checklist, links each criterion to evidence from the
  paper, and ranks candidates by how well they satisfy the criteria. Search is
  connected to a personal paper library and a feed for tracking new work.
- **Conclusion:** The authors report 93.70% accuracy for the validation step and
  22.26% recall for the end-to-end pipeline on TaxoBench. The results highlight
  evidence-based verification, while the overall recall indicates that many
  relevant papers remain undiscovered.

### AgenticScholar: Agentic Data Management with Pipeline Orchestration for Scholarly Corpora

[PDF](papers_SOTA/AgenticScholar.pdf) ·
[DOI: 10.1145/3802008](https://doi.org/10.1145/3802008)

- **Method:** AgenticScholar combines a structured knowledge graph for scholarly
  corpora, hybrid query planning, and a library of operators that can be composed
  into DAGs. An LLM planner translates natural-language requests into plans.
  Search combines BM25 for metadata constraints with dense retrieval for
  semantic intent, followed by LLM reranking. Operators support retrieval,
  graph traversal, synthesis, and knowledge discovery.
- **Conclusion:** The authors report improvements in effectiveness, efficiency,
  and interpretability on the evaluated tasks, as well as support for a broader
  range of scholarly queries than search alone. The evaluation currently
  focuses on selected areas of computer science; other disciplines may require
  domain-specific planning and reasoning.

### ScholarQuest: A Taxonomy-Guided Benchmark for Agentic Academic Paper Search in Open Literature Environments

[PDF](papers_SOTA/ScholarQuest.pdf) · [arXiv:2606.20235](https://arxiv.org/abs/2606.20235)

- **Method:** ScholarQuest builds a benchmark of 1,111 computer-science queries
  across four intents: method-oriented, setting-anchored, scope-controlled, and
  comparison-based. Gold sets are constructed through multi-source retrieval,
  query rewriting, citation-graph expansion, multi-stage relevance assessment,
  and human review. ScholarBase and a shared harness enable controlled
  comparisons of systems and agents.
- **Conclusion:** Agentic methods achieve higher overall Recall@100 than
  single-shot retrieval; the best system reaches 0.312 versus 0.212 for the
  strongest non-agentic baseline in this evaluation. Recall remains limited,
  scope control is difficult, and greater token use or effort does not guarantee
  better results. The benchmark focuses on computer science and arXiv, and
  primarily judges relevance from titles, abstracts, and metadata.

### AutoResearchBench: Benchmarking AI Agents on Complex Scientific Literature Discovery

[PDF](papers_SOTA/AutoResearchBench.pdf) · [arXiv:2604.25256](https://arxiv.org/abs/2604.25256)

- **Method:** AutoResearchBench creates 1,000 expert-curated queries over an
  arXiv corpus of more than three million full-text papers. Deep Research asks
  agents to identify a target paper from detailed evidence; Wide Research asks
  them to collect the complete set of papers satisfying given conditions. The
  data is built through a human--machine process with expert-verified answers,
  and the benchmark provides a search environment for evaluating multi-step
  agents.
- **Conclusion:** Even strong models achieve only 9.39% accuracy on Deep
  Research and 9.31% IoU on Wide Research in the paper's evaluation. The authors
  conclude that full-text browsing, scientific reasoning, handling conjunctive
  constraints, and comprehensive paper discovery remain major limitations;
  general web-browsing benchmark results do not adequately represent these
  capabilities.

## 5. Remaining gaps after the recent SOTA

The newer papers narrow several gaps identified in earlier drafts. WisPaper
already decomposes intent into a verification checklist and links criteria to
paper evidence; PAPER PILOT already supports clarification and editable
workflows; PaperScout studies policy optimization for multi-step search. These
capabilities should be treated as prior art, not proposed as untouched
innovations. The more defensible gaps are about independent verification,
coverage, robustness, and measurable trade-offs.

### 5.1 Evidence quality is not the same as evidence display

WisPaper explicitly requires evidence-backed candidate verification and reports
93.70\% validation accuracy, alongside 22.26\% end-to-end recall on TaxoBench
([WisPaper](https://arxiv.org/abs/2512.06879)). This is progress beyond a
generated relevance rationale. However, the reported validation accuracy and
overall recall measure different stages; they do not by themselves establish
independently verified quote authenticity or entailment across full paper text.
The inspected AstaBench grader consumes submitted `markdown_evidence`, but the
reviewed implementation does not establish an exact source-text authenticity
check ([grader](../../asta_repo/asta-bench/astabench/evals/paper_finder/eval.py#L51)).
Thus, provenance and faithfulness remain evaluation questions, not a claim that
no existing system attempts evidence grounding.

### 5.2 Coverage remains difficult to estimate

ScholarQuest reports that its best system reaches 0.312 Recall@100 on its
1,111-query CS benchmark, while noting that scope control remains difficult and
more planner tokens do not reliably improve recall
([ScholarQuest](https://arxiv.org/abs/2606.20235)). AutoResearchBench finds
low performance on full-text target identification and wide-set discovery
([AutoResearchBench](https://arxiv.org/abs/2604.25256)). These results expose
different failure modes, but neither establishes a general completeness
estimate for an arbitrary query or live index. Corpus scope, query intent, and
the answer-set construction process all affect what ``recall'' means.

### 5.3 Adaptivity must justify its cost

PaperScout and PAPER PILOT show active work on selecting or editing actions
during multi-step search ([PaperScout](https://arxiv.org/abs/2601.10029);
[PAPER PILOT](https://arxiv.org/abs/2607.00597)). Yet adaptivity alone is not
evidence of efficiency: ScholarQuest reports that additional planner-token
consumption does not consistently yield higher recall, while
AutoResearchBench reports limited gains from longer trajectories and more tool
calls. A useful open question is which query rewrite, citation hop, verification,
or reranking call produces enough marginal retrieval value to justify its
latency and cost.

### 5.4 Generalization and diversity need direct tests

Several recent evaluations have constrained domains or corpora: ScholarQuest
focuses on CS and arXiv-grounded literature, AutoResearchBench uses an arXiv
corpus, and PaSa's synthetic training queries are derived from leading AI
venues. AgenticScholar also notes that its current evaluation is concentrated
in selected CS fields ([PaSa](https://arxiv.org/abs/2501.10120);
[AgenticScholar](https://doi.org/10.1145/3802008)). Cross-disciplinary
generalization should therefore be measured rather than assumed. Similarly,
diversity-aware ranking remains a hypothesis: citation expansion can improve
discovery, but whether it over-concentrates results in popular methods or
citation communities requires a query-level analysis.

### 5.5 User feedback is prior art; persistent preference handling is open

PAPER PILOT already asks clarifying questions and applies feedback by editing
the search workflow. The remaining product question is whether preferences and
constraints can be carried across turns or sessions without silently changing
the research question. This requires explicit user control and evaluation of
constraint preservation, not merely adding a chat interface.

## 6. Recommendations for this project's agent

The following are design and evaluation recommendations informed by the
foundations and newer systems above. They are not claims of novelty:

1. **Keep a reproducible hybrid baseline.** Combine BM25 or equivalent lexical
   search with dense retrieval and rank fusion over a dated corpus; rerank only
   a bounded candidate set. This retains BEIR's robust lexical baseline while
   following hybrid scholarly retrieval designs such as AgenticScholar
   ([BEIR](https://arxiv.org/abs/2104.08663);
   [AgenticScholar](https://doi.org/10.1145/3802008)).
2. **Represent intent and task type explicitly.** Preserve topic, methods,
   setting, date, venue, exclusions, and evidence requirements as structured
   constraints. Evaluate navigational, metadata, semantic, method-oriented,
   scope-controlled, and comparison queries separately, drawing on
   PaperFindingBench and ScholarQuest rather than collapsing them into one
   average score ([ScholarQuest](https://arxiv.org/abs/2606.20235)).
3. **Treat agent actions as a policy and expose the workflow.** Log search,
   expansion, filtering, verification, and stopping actions. Compare against
   PaSa, PaperScout, and PAPER PILOT where feasible; their crawler/selector,
   sequence-level policy, and editable-workflow approaches are distinct
   baselines, not interchangeable labels for ``agentic search''
   ([PaSa](https://arxiv.org/abs/2501.10120);
   [PaperScout](https://arxiv.org/abs/2601.10029);
   [PAPER PILOT](https://arxiv.org/abs/2607.00597)).
4. **Make evidence auditable.** Show the source and span behind each criterion
   judgement, then separately measure exact quote support and entailment.
   WisPaper establishes checklist-based evidence verification as prior art, so
   a contribution must demonstrate stronger reliability or a measurable
   end-to-end benefit rather than merely displaying citations
   ([WisPaper](https://arxiv.org/abs/2512.06879)).
5. **Measure both relevance and coverage.** Report precision@k, recall against
   a carefully constructed pooled set, nDCG/MRR, hard-constraint pass rate,
   duplicate rate, and evidence faithfulness. Use full-text tasks when claims
   depend on details unavailable in abstracts, as motivated by
   AutoResearchBench ([AutoResearchBench](https://arxiv.org/abs/2604.25256)).
6. **Report efficiency and stopping quality.** Record latency, tokens, API
   calls, candidates inspected, and stopping reason. Compare quality-cost
   frontiers rather than assuming that longer trajectories or more tool calls
   help ([AstaBench](https://arxiv.org/abs/2510.21652);
   [ScholarQuest](https://arxiv.org/abs/2606.20235)).
7. **Control the evaluation and state its limits.** Freeze query sets and
   corpus cutoffs where possible, pool candidates from all systems, use blind
   independent relevance judgments, and report inter-annotator agreement.
   Do not compare raw scores across benchmarks with different corpora, gold-set
   construction, or metrics.

## 7. Bibliography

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

