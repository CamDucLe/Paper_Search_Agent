"use strict";

const HISTORY_KEY = "paperFinder.history.v1";
const HISTORY_LIMIT = 20;
const PAGE_SIZE = 10;
const SORTS = [
  { value: "relevance", label: "Relevance" },
  { value: "year", label: "Year (newest first)" },
  { value: "title", label: "Title" },
];
const EXAMPLES = [
  {
    title: "Explore specific research areas",
    items: [
      "Papers about efficient attention mechanisms in Transformer models",
      "Research on retrieval-augmented generation for long documents",
      "Papers about hyperspectral imagery classification with deep learning",
    ],
  },
  {
    title: "Find datasets and resources",
    items: ["Papers introducing a benchmark for scientific claim verification"],
  },
  {
    title: "Retrieve known papers",
    items: ["The Reformer: The Efficient Transformer paper"],
  },
];

const state = {
  papers: [],
  sort: "relevance",
  filters: { criteria: new Set(), years: new Set(), sources: new Set() },
  page: 1,
  selected: new Set(),
  activeHistoryId: null,
  running: false,
  timer: null,
};

const $ = (id) => document.getElementById(id);

/** Build a DOM node; all text goes through textContent so provider/LLM text is never parsed as HTML. */
function h(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (value === undefined || value === null || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value === true ? "" : value);
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

function safeUrl(value) {
  try {
    const url = new URL(value);
    return url.protocol === "https:" || url.protocol === "http:" ? url.href : null;
  } catch {
    return null;
  }
}

/* ---------- Views ---------- */

function showHome() {
  $("home-view").hidden = false;
  $("results-view").hidden = true;
  state.activeHistoryId = null;
  renderHistory();
  $("query").focus();
}

function showResults() {
  $("home-view").hidden = true;
  $("results-view").hidden = false;
}

function renderExamples() {
  const container = $("examples");
  for (const group of EXAMPLES) {
    container.append(
      h("div", { class: "example-group" },
        h("h3", { text: group.title }),
        group.items.map((text) =>
          h("button", {
            type: "button",
            text,
            onclick: () => {
              $("query").value = text;
              $("search-form").requestSubmit();
            },
          })
        )
      )
    );
  }
}

/* ---------- History ---------- */

function loadHistory() {
  try {
    const parsed = JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]");
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function saveHistory(entries) {
  try {
    localStorage.setItem(HISTORY_KEY, JSON.stringify(entries.slice(0, HISTORY_LIMIT)));
  } catch {
    // Storage can be full or disabled; history is a convenience, not required.
  }
}

function addHistory(entry) {
  saveHistory([entry, ...loadHistory().filter((item) => item.id !== entry.id)]);
  renderHistory();
}

function renderHistory() {
  const list = $("history");
  const entries = loadHistory();
  list.replaceChildren();
  $("clear-history").hidden = entries.length === 0;
  if (entries.length === 0) {
    list.append(h("li", { class: "empty", text: "No searches yet" }));
    return;
  }
  for (const entry of entries) {
    list.append(
      h("li", {},
        h("button", {
          type: "button",
          class: entry.id === state.activeHistoryId ? "active" : "",
          title: entry.query,
          text: entry.query,
          onclick: () => openHistory(entry),
        })
      )
    );
  }
}

function openHistory(entry) {
  if (state.running) return;
  state.activeHistoryId = entry.id;
  showResults();
  $("user-bubble").textContent = entry.query;
  $("steps").replaceChildren(...(entry.steps || []).map(stepFromRecord));
  $("steps").classList.remove("collapsed");
  $("status-text").textContent = `Researched for ${entry.elapsed} seconds`;
  renderSummary(entry.result);
  loadPapers(entry.result);
  renderHistory();
}

/* ---------- Streaming search ---------- */

async function runSearch(query, options) {
  if (state.running) return;
  state.running = true;
  const startedAt = Date.now();
  const stepRecords = [];
  const entryId = String(startedAt);
  state.activeHistoryId = null;

  showResults();
  $("user-bubble").textContent = query;
  $("steps").replaceChildren();
  $("steps").classList.remove("collapsed");
  $("summary").hidden = true;
  state.papers = [];
  resetFilters(false);
  renderPapers();
  renderInsights();
  $("paper-count").textContent = "Searching…";
  $("submit").disabled = true;

  const tick = () => {
    $("status-text").textContent = `Researching… ${Math.round((Date.now() - startedAt) / 1000)}s`;
  };
  tick();
  state.timer = setInterval(tick, 1000);

  let finalElapsed = null;
  try {
    const response = await fetch("/api/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, ...options }),
    });
    if (!response.ok || !response.body) {
      throw new Error(`Server returned HTTP ${response.status}.`);
    }
    for await (const event of readNdjson(response.body)) {
      if (event.type === "progress") {
        const record = progressRecord(event);
        stepRecords.push(record);
        $("steps").append(stepFromRecord(record));
      } else if (event.type === "result") {
        finalElapsed = event.elapsed_seconds;
        state.running = false;
        renderSummary(event.result);
        loadPapers(event.result);
        addHistory({
          id: entryId,
          query,
          mode: options.mode,
          elapsed: finalElapsed,
          steps: stepRecords,
          result: event.result,
        });
        state.activeHistoryId = entryId;
      } else if (event.type === "error") {
        finalElapsed = event.elapsed_seconds;
        throw new Error(event.error);
      }
    }
    if (finalElapsed === null) throw new Error("The search ended without a result.");
    $("status-text").textContent = `Researched for ${finalElapsed} seconds`;
  } catch (error) {
    const elapsed = Math.round((Date.now() - startedAt) / 1000);
    $("status-text").textContent = `Stopped after ${elapsed} seconds`;
    $("steps").append(
      stepFromRecord({ kind: "failed", title: "Search failed", details: [String(error.message || error)] })
    );
    state.running = false;
    $("paper-count").textContent = "No results";
    $("papers").replaceChildren(
      h("div", { class: "empty-state", text: "The search failed. See the steps on the left." })
    );
    $("pager").replaceChildren();
  } finally {
    clearInterval(state.timer);
    state.running = false;
    $("submit").disabled = false;
    renderHistory();
  }
}

async function* readNdjson(body) {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  while (true) {
    const { value, done } = await reader.read();
    buffer += decoder.decode(value || new Uint8Array(), { stream: !done });
    let newline;
    while ((newline = buffer.indexOf("\n")) >= 0) {
      const line = buffer.slice(0, newline).trim();
      buffer = buffer.slice(newline + 1);
      if (line) yield JSON.parse(line);
    }
    if (done) break;
  }
  if (buffer.trim()) yield JSON.parse(buffer);
}

function progressRecord(event) {
  const data = event.data || {};
  if (event.stage === "plan") {
    const plan = data.plan || {};
    return {
      kind: "done",
      title: "Analyzed intent and planned queries",
      details: [
        `Interpreted intent: ${plan.content || ""}`,
        ...(plan.criteria || []).map((criterion) => `Criterion: ${criterion}`),
        ...(data.search_queries || []).map((query) => `Query: ${query}`),
      ],
    };
  }
  if (event.stage === "retrieve") {
    return { kind: "done", title: `Retrieved candidates (round ${data.iteration})`, details: [event.message] };
  }
  if (event.stage === "assess") {
    return { kind: "done", title: "Judged relevance from titles and abstracts", details: [event.message] };
  }
  const queries = data.should_continue ? (data.search_queries || []).map((q) => `Next query: ${q}`) : [];
  return {
    kind: "done",
    title: data.should_continue ? "Coverage gap found, refining search" : "Decided to stop",
    details: [event.message, ...queries],
  };
}

function stepFromRecord(record) {
  const items = (record.details || []).filter(Boolean);
  return h("li", { class: record.kind === "failed" ? "failed" : "" },
    h("div", { class: "step-title", text: record.title }),
    items.length
      ? h("ul", {}, items.map((text) => h("li", { text })))
      : null
  );
}

function renderSummary(result) {
  const box = $("summary");
  box.hidden = false;
  box.replaceChildren(
    h("div", { class: "step-title", text: `Found ${result.papers.length} relevant papers` }),
    h("div", { class: "detail", text: result.stop_reason }),
    h("div", { class: "detail", text: `Rounds used: ${result.iterations}` })
  );
}

/* ---------- Papers ---------- */

function loadPapers(result) {
  state.papers = result.papers.map((item, index) => ({
    id: `${item.paper.source}:${item.paper.paper_id}`,
    rank: index,
    title: item.paper.title,
    authors: item.paper.authors || [],
    year: item.paper.year,
    source: item.paper.source,
    url: safeUrl(item.paper.url),
    abstract: item.paper.abstract,
    rationale: item.rationale,
    criteria: item.matched_criteria || [],
  }));
  state.selected.clear();
  state.page = 1;
  resetFilters(false);
  renderInsights();
  renderPapers();
}

function visiblePapers() {
  const { criteria, years, sources } = state.filters;
  const list = state.papers.filter(
    (paper) =>
      [...criteria].every((name) => paper.criteria.includes(name)) &&
      (years.size === 0 || years.has(paper.year)) &&
      (sources.size === 0 || sources.has(paper.source))
  );
  if (state.sort === "year") list.sort((a, b) => (b.year || 0) - (a.year || 0) || a.rank - b.rank);
  else if (state.sort === "title") list.sort((a, b) => a.title.localeCompare(b.title));
  else list.sort((a, b) => a.rank - b.rank);
  return list;
}

function sourceLabel(source) {
  return source === "arxiv" ? "arXiv" : source === "semantic_scholar" ? "Semantic Scholar" : source;
}

function authorLine(authors) {
  if (authors.length === 0) return "Authors unavailable";
  const shown = authors.slice(0, 4).join(", ");
  return authors.length > 4 ? `${shown} +${authors.length - 4} authors` : shown;
}

function renderPapers() {
  const list = visiblePapers();
  const pages = Math.max(1, Math.ceil(list.length / PAGE_SIZE));
  state.page = Math.min(state.page, pages);
  const slice = list.slice((state.page - 1) * PAGE_SIZE, state.page * PAGE_SIZE);

  if (!state.running) {
    $("paper-count").textContent =
      list.length === state.papers.length
        ? `${list.length} Papers`
        : `${list.length} of ${state.papers.length} Papers`;
  }
  const container = $("papers");
  container.replaceChildren();
  if (slice.length === 0) {
    container.append(
      h("div", { class: "empty-state", text: state.running ? "Working on it…" : "No papers match." })
    );
  }
  for (const paper of slice) container.append(paperCard(paper));
  renderPager(pages);
}

function paperCard(paper) {
  const evidence = h("div", { class: "evidence", hidden: true, text: paper.abstract || "No abstract available." });
  const toggle = h("button", {
    type: "button",
    class: "link-btn",
    text: "Show evidence",
    onclick: () => {
      evidence.hidden = !evidence.hidden;
      toggle.textContent = evidence.hidden ? "Show evidence" : "Hide evidence";
    },
  });
  const copy = h("button", {
    type: "button",
    class: "link-btn",
    text: "Copy BibTeX",
    onclick: async () => {
      try {
        await navigator.clipboard.writeText(toBibtex(paper));
        copy.textContent = "Copied";
      } catch {
        copy.textContent = "Copy failed";
      }
      setTimeout(() => (copy.textContent = "Copy BibTeX"), 1500);
    },
  });
  const checkbox = h("input", {
    type: "checkbox",
    "aria-label": `Select ${paper.title}`,
    checked: state.selected.has(paper.id),
    onchange: (event) => {
      if (event.target.checked) state.selected.add(paper.id);
      else state.selected.delete(paper.id);
    },
  });
  checkbox.checked = state.selected.has(paper.id);
  const title = paper.url
    ? h("a", { href: paper.url, target: "_blank", rel: "noopener noreferrer", text: paper.title })
    : paper.title;

  return h("article", { class: "paper" },
    checkbox,
    h("div", {},
      h("h4", {}, title),
      h("div", { class: "meta" },
        h("span", { class: "badge", text: sourceLabel(paper.source) }),
        `${authorLine(paper.authors)} • ${paper.year ?? "year n/a"}`
      ),
      h("div", { class: "relevance-box" },
        h("span", { class: "relevance-label", text: "Highly Relevant: " }),
        paper.rationale,
        paper.criteria.length
          ? h("div", { class: "chips" }, paper.criteria.map((name) => h("span", { class: "chip", text: name })))
          : null,
        evidence
      ),
      h("div", { class: "paper-actions" }, toggle, copy)
    )
  );
}

function renderPager(pages) {
  const nav = $("pager");
  nav.replaceChildren();
  if (pages <= 1) return;
  for (let page = 1; page <= pages; page++) {
    nav.append(
      h("button", {
        type: "button",
        class: page === state.page ? "current" : "",
        text: String(page),
        onclick: () => {
          state.page = page;
          renderPapers();
          $("papers").scrollIntoView({ block: "start" });
        },
      })
    );
  }
}

/* ---------- Insights ---------- */

function countBy(papers, valuesOf) {
  const counts = new Map();
  for (const paper of papers) {
    for (const value of valuesOf(paper)) counts.set(value, (counts.get(value) || 0) + 1);
  }
  return counts;
}

function optionList(containerId, counts, selected, labelOf, order) {
  const container = $(containerId);
  container.replaceChildren();
  const keys = [...counts.keys()].sort(order);
  if (keys.length === 0) {
    container.append(h("div", { class: "count", text: "None" }));
    return;
  }
  for (const key of keys) {
    const input = h("input", {
      type: "checkbox",
      onchange: (event) => {
        if (event.target.checked) selected.add(key);
        else selected.delete(key);
        state.page = 1;
        renderPapers();
      },
    });
    input.checked = selected.has(key);
    container.append(
      h("label", {}, input, h("span", {}, labelOf(key), " ", h("span", { class: "count", text: `(${counts.get(key)})` })))
    );
  }
}

function renderInsights() {
  const sortBox = $("sort-options");
  sortBox.replaceChildren();
  for (const option of SORTS) {
    const input = h("input", {
      type: "radio",
      name: "sort",
      value: option.value,
      onchange: () => {
        state.sort = option.value;
        state.page = 1;
        renderPapers();
      },
    });
    input.checked = state.sort === option.value;
    sortBox.append(h("label", {}, input, h("span", { text: option.label })));
  }
  optionList("criteria-options", countBy(state.papers, (p) => p.criteria), state.filters.criteria,
    (name) => name, (a, b) => a.localeCompare(b));
  optionList("year-options", countBy(state.papers, (p) => (p.year ? [p.year] : [])), state.filters.years,
    (year) => String(year), (a, b) => b - a);
  optionList("source-options", countBy(state.papers, (p) => [p.source]), state.filters.sources,
    sourceLabel, (a, b) => a.localeCompare(b));
}

function resetFilters(rerender = true) {
  state.filters.criteria.clear();
  state.filters.years.clear();
  state.filters.sources.clear();
  state.sort = "relevance";
  state.page = 1;
  if (rerender) {
    renderInsights();
    renderPapers();
  }
}

/* ---------- Export ---------- */

function exportTargets() {
  const list = visiblePapers();
  const chosen = list.filter((paper) => state.selected.has(paper.id));
  return chosen.length ? chosen : list;
}

function bibKey(paper) {
  const surname = (paper.authors[0] || "paper").split(/\s+/).pop().replace(/[^A-Za-z]/g, "");
  const word = (paper.title.match(/[A-Za-z]{4,}/) || ["paper"])[0];
  return `${surname}${paper.year || ""}${word}`.toLowerCase();
}

function toBibtex(paper) {
  const fields = [`  title = {${paper.title}}`];
  if (paper.authors.length) fields.push(`  author = {${paper.authors.join(" and ")}}`);
  if (paper.year) fields.push(`  year = {${paper.year}}`);
  if (paper.url) fields.push(`  url = {${paper.url}}`);
  return `@misc{${bibKey(paper)},\n${fields.join(",\n")}\n}`;
}

function download(filename, text, type) {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const link = h("a", { href: url, download: filename });
  document.body.append(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}

/* ---------- Wiring ---------- */

$("search-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const query = $("query").value.trim();
  if (!query) return;
  runSearch(query, {
    mode: $("mode").value,
    results_per_query: Number($("results-per-query").value),
    target_papers: Number($("target-papers").value),
  });
});
$("query").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) $("search-form").requestSubmit();
});
$("new-search").addEventListener("click", () => {
  if (state.running) return;
  $("query").value = "";
  showHome();
});
$("clear-history").addEventListener("click", () => {
  saveHistory([]);
  renderHistory();
});
$("toggle-steps").addEventListener("click", () => {
  const steps = $("steps");
  steps.classList.toggle("collapsed");
  $("toggle-steps").textContent = steps.classList.contains("collapsed") ? "Expand steps" : "Collapse steps";
});
$("reset-filters").addEventListener("click", () => resetFilters());
$("export-json").addEventListener("click", () => {
  const rows = exportTargets().map(({ rank, ...paper }) => paper);
  download("papers.json", JSON.stringify(rows, null, 2), "application/json");
});
$("export-bib").addEventListener("click", () => {
  download("papers.bib", exportTargets().map(toBibtex).join("\n\n") + "\n", "application/x-bibtex");
});
$("mode").addEventListener("change", () => {
  $("mode-hint").textContent =
    $("mode").value === "deep"
      ? "Deep: up to 3 loops, with a coverage check between loops. Slower, better for complex requests."
      : "Standard: 1 loop (one retrieval round), faster. Good for direct, straightforward queries.";
});

renderExamples();
renderHistory();
