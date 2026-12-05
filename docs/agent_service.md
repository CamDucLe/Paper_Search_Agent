# Paper-finder agent service

## 1. Scope

The production agent in [`src/agent/`](../src/agent) is a bounded, in-process
paper-finding service built with Gemini, LangChain's Gemini adapter, and
LangGraph. It is informed by the Asta pipeline reviewed in
[`1_ASTA_FIND_PAPERS_REVIEW.md`](./review/1_ASTA_FIND_PAPERS_REVIEW.md), but it
is not a reproduction of the live Asta Find Papers product.

Current implementation:

- analyzes and rewrites a natural-language paper request with Gemini;
- searches arXiv by default, with Semantic Scholar available as an opt-in provider;
- proposes landmark paper titles as additional search terms;
- deduplicates candidates;
- judges paper title/abstract relevance with Gemini;
- repeats with follow-up queries and citation expansion;
- stops at a relevance target, a Gemini coverage decision, or three iterations;
- returns observable stopping evidence and per-paper rationales.

Current omissions:

- no private Vespa/dense retrieval index;
- no metadata-specific routing by author, venue, or year;
- no full-text verification;
- no per-paper venue or citation count (arXiv does not provide them);
- no calibrated stopping confidence;
- no measured claim that this agent outperforms Asta or Google Scholar.

## 2. Current LangGraph flow

```mermaid
flowchart TD
    START([START]) --> PLAN["plan<br/>Gemini analyzes intent<br/>extracts criteria, rewrites queries,<br/>proposes possible landmark titles"]

    PLAN --> RETRIEVE["retrieve<br/>run every query through arXiv<br/>and Semantic Scholar"]
    RETRIEVE --> MORE{"iteration > 1?"}
    MORE -->|"no"| DEDUP{"merge + deduplicate<br/>by stable paper identity"}
    MORE -->|"yes"| CITATIONS["citation expansion<br/>up to 5 prior highly relevant<br/>Semantic Scholar papers"]
    CITATIONS --> DEDUP
    DEDUP --> ASSESS["assess<br/>Gemini judges only title + abstract<br/>in batches of at most 16"]
    ASSESS --> DECIDE["decide<br/>inspect score and iteration"]

    DECIDE --> TARGET{"highly relevant count<br/>meets target?"}
    TARGET -->|"yes"| OUTPUT["sort highly relevant papers<br/>and emit AgentResult"]

    TARGET -->|"no"| LIMIT{"iteration reached<br/>maximum?"}
    LIMIT -->|"yes"| OUTPUT
    LIMIT -->|"no"| COVERAGE["Gemini coverage check<br/>stop, reason, next_queries"]

    COVERAGE --> COVERED{"stop == true or<br/>no usable next queries?"}
    COVERED -->|"yes"| OUTPUT
    COVERED -->|"no"| NEXT["replace search_queries<br/>with coverage-gap rewrites"]

    NEXT --> RETRIEVE
    OUTPUT --> END([END])
```

The graph itself has four LangGraph nodes:

```text
START -> plan -> retrieve -> assess -> decide -> END
                         ^                    |
                         +------ continue -----+
```

The `retrieve` node performs citation expansion internally from the second
iteration onward. Deduplication is part of that node, not a separate LangGraph
node.

## 3. State carried between nodes

| Field | Purpose |
| --- | --- |
| `query` | Original non-empty user request |
| `plan` | Structured `content`, `criteria`, `search_queries`, and `suggested_titles` |
| `search_queries` | Queries for the next retrieval iteration |
| `candidates` | Deduplicated provider papers |
| `judged` | `JudgedPaper` records for all previously assessed candidates |
| `judged_keys` | Canonical IDs already assessed |
| `iteration` | Completed retrieval iterations, starting from 1 |
| `target_papers` | Required number of relevance-2 papers, default 20 |
| `stop_reason` | Final quota, coverage, or iteration-limit reason |
| `should_continue` | Conditional edge flag |
| `trace` | Human-readable step counts and decisions |

Only newly discovered candidates are judged on a later iteration. This avoids
rejudging the same paper after every citation/query expansion.

## 4. Node behavior

### 4.1 `plan`

Gemini returns one JSON object containing:

```json
{
  "content": "concise interpretation of the paper request",
  "criteria": ["observable relevance criterion"],
  "search_queries": ["complementary lexical or semantic query"],
  "suggested_titles": ["possible landmark title"]
}
```

Bounds:

- at most 4 rewritten `search_queries`;
- at most 3 `suggested_titles`;
- at most 5 combined queries after deduplication;
- at most 6 stored relevance criteria.

Suggested titles are **search query variants**, not verified seed papers. They
are not inserted directly into the candidate result set.

If Gemini provides no usable queries, the planned `content` string becomes the
fallback query.

### 4.2 `retrieve`

For each active query, the graph calls every selected provider (arXiv by
default; `both` adds Semantic Scholar):

```mermaid
flowchart LR
    Q["search query"] --> A["arXiv keyword search"]
    Q --> S["Semantic Scholar keyword search"]
    A --> M["candidate merge"]
    S --> M
    R["up to 5 relevance-2 Semantic Scholar papers"] --> C["citation search"]
    C --> M
```

Citation search runs only when `iteration > 1`:

- arXiv's `related()` adapter currently returns no results;
- Semantic Scholar requests citing papers for at most five previous
  highly relevant papers;
- the graph requests at most eight citing papers per seed.

Provider defaults:

| Channel | Limit | Provider data |
| --- | ---: | --- |
| arXiv keyword search | 10/query | arXiv ID, title, abstract, year, URL |
| Semantic Scholar keyword search | 10/query | Corpus ID, title, abstract, year, URL, external IDs |
| Semantic Scholar citations | 8/seed | citing paper Corpus ID and metadata |

All provider requests share one synchronous rate limiter. The production
factory sets its minimum interval to **2 seconds**, including calls between
different providers. The code does not run provider requests concurrently, so
the limiter is deterministic and avoids accidental bursts.

Provider, JSON, or XML errors are raised explicitly. They are not converted
into an empty successful paper list.

### 4.3 Merge and deduplication

Each `Paper` has a canonical `deduplication_key`:

- arXiv paper: `arxiv:<normalized-arxiv-id>`;
- Semantic Scholar paper with an `ArXiv` external ID: the same
  `arxiv:<normalized-arxiv-id>`;
- other Semantic Scholar paper: `semantic_scholar:<corpus-id>`.

This allows versions of the same paper returned by both providers to be
merged. The first paper encountered for a canonical key is retained.

### 4.4 `assess`

Only title and abstract are given to Gemini. Each provider paper batch contains
at most 16 candidates. Gemini must return exactly one ordered judgement per
paper, using the same canonical key:

```json
{
  "judgements": [
    {
      "key": "arxiv:2401.00001",
      "relevance": 2,
      "rationale": "Why title/abstract evidence matches",
      "matched_criteria": ["criterion copied or satisfied"]
    }
  ]
}
```

Relevance scale:

| Score | Meaning | Final output? |
| ---: | --- | --- |
| `0` | not relevant | no |
| `1` | somewhat relevant | no |
| `2` | highly relevant | yes |

The prompt forbids details not present in title/abstract. This is a relevance
judgement rule, not full-text evidence verification. Ordered keys, score values,
rationales, and response JSON are validated; malformed model output fails.

### 4.5 `decide`

Stopping is evaluated in this exact order:

1. **Target quota:** if relevance-2 paper count is at least `target_papers`,
   stop without an additional coverage LLM call.
2. **Iteration bound:** if the completed iteration is at
   `max_iterations`, stop. The CLI allows only `1`, `2`, or `3`.
3. **Coverage check:** otherwise Gemini receives the original query, planned
   criteria, and up to 10 highly relevant papers' title/abstracts.
4. **Coverage stop:** if Gemini returns `stop=true`, stop with its reason.
5. **Continuation:** if `stop=false` and usable `next_queries` exist, replace
   the active search queries and return to `retrieve`.
6. **Invalid continuation:** if `stop=false` but no usable query is returned,
   stop explicitly with that reason.

The coverage decision is currently an evidence-linked improvement hypothesis,
not a calibrated confidence estimate.

## 5. Final ranking and output

Only relevance-2 papers are returned. They are sorted deterministically by:

1. matched-criteria count descending;
2. publication year descending;
3. source ascending;
4. provider paper ID ascending.

The final `AgentResult` contains:

```json
{
  "query": "original query",
  "papers": [
    {
      "paper": {
        "paper_id": "provider identifier",
        "title": "...",
        "abstract": "...",
        "year": 2024,
        "source": "arxiv or semantic_scholar",
        "url": "...",
        "aliases": ["arxiv:2401.00001"]
      },
      "relevance": 2,
      "rationale": "...",
      "matched_criteria": ["..."]
    }
  ],
  "iterations": 2,
  "stop_reason": "...",
  "evidence": [
    "trace entry for planning, retrieval, assessment, and stopping"
  ]
}
```

`relevance` is serialized from the integer `RelevanceLevel` enum. `evidence` is
an execution trace, not source-span verification. The current result retains the
model rationale but no copied abstract spans or character offsets.

## 6. Configuration and run command

Environment variables:

```bash
export GOOGLE_API_KEY="..."
# or:
export GEMINI_API_KEY="..."

# Only needed with --providers semantic_scholar or both. It must be a valid
# Semantic Scholar API key; an invalid key makes the API return HTTP 403.
export SEMANTIC_SCHOLAR_TOKEN="..."
```

Run:

```bash
uv run python -m src.agent.cli \
  "papers on clustering-based efficient attention in Transformer models" \
  --target-papers 20 \
  --max-iterations 3 \
  --results-per-query 10 \
  --model gemini-3.5-flash-lite
```

The default provider is arXiv only. Semantic Scholar is enabled explicitly:

```bash
uv run python -m src.agent.cli \
  "efficient attention mechanisms for transformers" \
  --providers both
```

Semantic Scholar failures are not silently ignored: HTTP 403 (invalid API key)
or 429 (rate limit) is raised. Without a key the anonymous pool is shared and is
frequently rate limited. Citation expansion needs Semantic Scholar, so it is
inactive in the default arXiv-only mode (arXiv's `related()` returns nothing).

CLI options:

| Option | Default | Constraint |
| --- | ---: | --- |
| `--target-papers` | 20 | positive |
| `--max-iterations` | 3 | 1, 2, or 3 |
| `--results-per-query` | 10 | positive |
| `--model` | `gemini-3.5-flash-lite` | Gemini model accepted by LangChain |
| `--providers` | `arxiv` | `arxiv`, `semantic_scholar`, or `both` |

`gemini-3.5-flash-lite` uses fixed model sampling defaults. The agent therefore
does not set `temperature`; LangChain model responses can still be constrained
through strict JSON schema validation performed by the application.

`results_per_citation_seed` defaults to 8 in code and is not yet exposed by the
CLI.

## 7. Web UI

[`src/app/`](../src/app) serves a single-page UI modelled on the Asta Find
Papers layout (see `review/try_out_Find_Papers/`): a search box with
Standard/Deep depth, a left panel streaming the agent's steps, a paper list,
and an Insights panel for sorting and filtering.

Helper scripts in [`scripts/`](../scripts) load `.env` and run from the repo
root:

```bash
scripts/start_app.sh                 # web UI at http://127.0.0.1:8000
scripts/start_app.sh --port 8080
scripts/run_agent.sh "your query"    # one CLI run, prints JSON
scripts/run_agent.sh "your query" --max-iterations 1 --target-papers 5
```

### Parameters the app passes to the agent

The search form sends `query`, `mode`, `results_per_query`, and `target_papers`.
Everything else is a server default (see `SearchRequest` and `create_app` in
`src/app/server.py`).

| Parameter | Value in the app | Where it comes from |
| --- | --- | --- |
| `max_iterations` | Standard = 1 loop, Deep = 3 loops | "Depth" select |
| `results_per_query` | 10, 15, 20, or 25 (default 10) | "Results per query" select |
| `target_papers` | 10, 15, 20, or 25 (default 20) | "Target papers" select |
| `providers` | `arxiv` only | `SearchRequest` default; the UI does not send it |
| `results_per_citation_seed` | 8 (used only with Semantic Scholar) | `PaperFinderConfig` default |
| Model | `gemini-3.5-flash-lite` | `PaperFinderConfig` default; not configurable in the UI |
| provider request spacing | 2 s, shared by all requests | one `RequestLimiter` per server process |

A loop is one retrieve -> judge -> decide round. `results_per_query` is the
number of candidates requested per query and provider, so it raises the number
of papers Gemini must judge (and the run time) rather than the number returned.
`target_papers` is both the early-stop threshold (papers judged highly
relevant) and the maximum number of papers returned. The server rejects any
other value of these two fields with HTTP 422.

Fixed in the agent code, not exposed by the app: at most 5 queries per
iteration, 16 papers per Gemini relevance call, and 5 citation seeds.

To use Semantic Scholar from the app, call `POST /api/search` with
`"providers": "both"`. The CLI script exposes all options as flags
(`--target-papers`, `--providers`, `--results-per-query`, `--model`).

| Asta feature | This UI |
| --- | --- |
| Standard / Deep search | Standard = 1 retrieval round, Deep = up to 3 rounds |
| "Researched for N seconds" with intent and criteria steps | Live step list streamed from each graph node, with the elapsed time |
| Paper cards with relevance reason, criteria chips, evidence | Rationale, matched-criteria chips, abstract under "Show evidence" |
| Sort by relevance/year/title | Relevance (agent order), year, title |
| Criteria / year / source filters with counts | Same; criteria filters combine with AND |
| Copy BibTeX, export | Per-paper BibTeX, export JSON/BibTeX of selected or filtered papers |
| Explorations history | Last 20 searches kept in the browser's `localStorage` |

Not provided: the relevance-level filter (the agent only returns papers judged
`2`), venue and citation count, and sign-in. Search depth maps only to the
iteration limit; every request uses arXiv unless a different provider is added
to the API request.

HTTP API:

- `POST /api/search` with JSON `{"query": "...", "mode": "standard|deep",
  "providers": "arxiv|semantic_scholar|both", "target_papers": 10|15|20|25,
  "results_per_query": 10|15|20|25}`.
- The response is newline-delimited JSON (`application/x-ndjson`): zero or more
  `{"type": "progress", "stage", "message", "data", "elapsed_seconds"}`, then
  exactly one `{"type": "result", "result": <AgentResult>}` or
  `{"type": "error", "error": "..."}`. A failure after streaming starts is
  reported as the `error` event because the HTTP status is already sent;
  invalid input is rejected with HTTP 422 before streaming.
- A single rate limiter (2 s between provider requests) is shared by all
  requests, so concurrent users queue instead of multiplying provider traffic.

All paper text comes from external providers and Gemini, so the page renders it
with `textContent` only and never as HTML. The server has no authentication;
bind it to localhost, as it does by default, unless you add one.

## 8. Cost bounds

With defaults, one iteration can issue:

- at most 2 providers × 5 search queries = 10 keyword searches;
- up to 5 Semantic Scholar citation requests from iteration 2 onward;
- no more than 3 iterations;
- at least 2 seconds between every provider request;
- one Gemini plan call;
- one Gemini assessment call per batch of 16 new candidates;
- at most one Gemini coverage call after each non-final, under-target iteration.

Actual provider counts, latency, and token/model cost are not currently
persisted as an evaluation report. They need to be added before a rigorous cost
comparison.

## 9. Testing

Unit tests mock Gemini and provider tools; they do not use network calls or paid
API access:

```bash
uv run pytest tests/agent_tests tests/app_tests
```

They cover:

- query planning and fallback;
- two-iteration continuation;
- candidate deduplication;
- citation expansion;
- final quota stopping;
- iteration-limit stopping;
- invalid Gemini key/order/score handling;
- arXiv and Semantic Scholar response parsing;
- cross-provider canonical deduplication;
- configuration validation;
- `stream()` event order, and the NDJSON API: progress/result/error events,
  request validation, and static assets.

## 10. Evidence-based design decisions

This implementation adopts these Asta review findings:

- intent analysis is separate from retrieval;
- lexical/keyword and other candidate channels are independent;
- candidate sources are merged before relevance filtering;
- relevance is judged before final output;
- stopping uses an explicit highly relevant target;
- citation expansion is bounded and supplementary.

It deliberately does not claim:

- Semantic Scholar is exhaustive;
- LLM title/abstract judgements are expert gold labels;
- a higher result count means better retrieval;
- one AstaBench semantic score establishes superiority;
- the current pipeline reproduces Asta's dense/Vespa index or live UI.

## 11. Evaluation and innovation work

The current innovation hypothesis is an **evidence-linked coverage stop**:
Gemini extracts observable criteria, sees which criteria are matched by the
current title/abstract evidence, and proposes queries only for uncovered
aspects.

To determine whether it helps, evaluate at least:

- baseline: hybrid retrieval without coverage check/citation expansion;
- ablation A: quota stop only;
- ablation B: coverage rewrite without citation expansion;
- full agent;
- ScholarQuest recall using arXiv gold IDs;
- PaperFindingBench navigational/metadata F1 and semantic LLM judgement
  separately;
- blinded independent relevance labels;
- latency, provider requests, Gemini calls, token cost, and duplicate rate;
- query-level variance and confidence intervals.

PaperFindingBench semantic recall is estimated rather than exact. Keep it
separate from ScholarQuest and do not average the two as if their labels were
equivalent.
