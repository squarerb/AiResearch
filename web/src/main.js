import { TopicMap } from "./map.js";
import { growthBars, shareLines, sparkline, table, makeTooltip, fmtChange, LINE_SLOTS } from "./charts.js";
import { escapeHtml, pct } from "./util.js";
import { architecture } from "./arch.js";

const BASE = import.meta.env.BASE_URL;
const RECENT = [2025, 2026];
const PAST = [2022, 2023];
const MIN_PAST_PAPERS = 40; // a topic needs this many papers a year in PAST to get a growth figure

const $ = (id) => document.getElementById(id);
const tooltip = makeTooltip();

// null for a missing file (some servers answer a missing file with the HTML page instead of a 404)
const getJSON = (f) => fetch(`${BASE}data/${f}`).then((r) => (r.ok ? r.json() : null)).catch(() => null);
const getBin = (f, T) => fetch(`${BASE}data/${f}`).then((r) => r.arrayBuffer()).then((b) => new T(b));

// ---------- theme toggle (the OS setting is the default; the toggle wins both ways)
$("theme-toggle").addEventListener("click", () => {
  const root = document.documentElement;
  const dark = root.dataset.theme ? root.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
  root.dataset.theme = dark ? "light" : "dark";
  state.map?.render();
});

const state = { lines: [] }; // lines: [{ id, slot }] - a topic keeps its colour slot while it stays selected

async function main() {
  const [topics, coords, topicOf, sample, titles] = await Promise.all([
    getJSON("topics.json"), getBin("coords.bin", Float32Array), getBin("topic_ids.bin", Uint16Array),
    getBin("map_sample.bin", Uint32Array), getJSON("map_titles.json"),
  ]);
  const topicById = new Map(topics.topics.map((t) => [t.id, t]));
  Object.assign(state, { topics, topicById, coords, topicOf, sample, titles });

  $("subtitle").textContent = "Every AI and machine-learning paper on arXiv, grouped into topics and tracked over time. Papers up to 3 December 2026.";
  drawStats();

  state.map = new TopicMap($("map"), $("map-tooltip"), { topics, coords, topicOf, sample, titles, topicById, get searchMeta() { return state.searchMeta; } }, { onPickTopic: selectTopic });

  drawGrowth();
  loadQA();
  initSearch();
}

// ---------- headline numbers
function drawStats() {
  const { n_papers, topics, areas, years, year_totals } = state.topics;
  const top = growthRows().sort((a, b) => b.change - a.change)[0];
  const k = (n) => (n >= 1e5 ? `${Math.round(n / 1000)}k` : `${+(n / 1000).toFixed(1)}k`);
  const at = (y) => year_totals[years.indexOf(y)];
  const tiles = [
    [n_papers.toLocaleString(), "AI/ML papers on arXiv"],
    [String(topics.length), `topics in ${areas.length} broad areas`],
    [`×${Math.round(top.change + 1)}`, `share of papers on ${top.label}, 2025–26 vs 2022–23`],
    [`${k(at(2015))} → ${k(at(2026))}`, "AI papers per year, 2015 → 2026"],
  ];
  $("stats").innerHTML = tiles.map(([v, l]) => `<div class="stat"><div class="stat-value">${escapeHtml(v)}</div><div class="stat-label">${escapeHtml(l)}</div></div>`).join("");
}

// ---------- growth
function growthRows() {
  const { years, topics } = state.topics;
  const idx = (ys) => ys.map((y) => years.indexOf(y)).filter((i) => i >= 0);
  const pi = idx(PAST), ri = idx(RECENT);
  const mean = (a, ii) => ii.reduce((s, i) => s + a[i], 0) / Math.max(ii.length, 1);
  return topics
    .filter((t) => mean(t.count, pi) >= MIN_PAST_PAPERS)
    .map((t) => {
      const base = mean(t.share, pi), recent = mean(t.share, ri);
      return { id: t.id, label: t.label, base, recent, change: recent / base - 1 };
    });
}

function drawGrowth() {
  const rows = growthRows();
  const rising = [...rows].sort((a, b) => b.change - a.change).slice(0, 10).filter((r) => r.change > 0);
  const fading = [...rows].sort((a, b) => a.change - b.change).slice(0, 10).filter((r) => r.change < 0);
  growthBars($("rising"), rising, { colorVar: "--series-1", onPick: selectTopic, tooltip });
  growthBars($("fading"), fading, { colorVar: "--div-neg", onPick: selectTopic, tooltip });

  const all = [...rows].sort((a, b) => b.change - a.change);
  table($("growth-table"), ["Topic", "Share 2022–23", "Share 2025–26", "Change"],
    all.map((r) => [r.label, pct(r.base, 2), pct(r.recent, 2), fmtChange(r.change)]), [1, 2, 3]);
  toggle("growth-table-toggle", "growth-table");

  // start the line chart with the three fastest risers
  for (const r of rising.slice(0, 3)) addLine(r.id);
  drawLines();
  toggle("lines-table-toggle", "lines-table");
  // open the side panel on the fastest-rising topic, so first-time visitors see what it shows
  if (rising.length) selectTopic(rising[0].id);
}

function toggle(buttonId, tableId) {
  $(buttonId).addEventListener("click", () => {
    const t = $(tableId);
    t.hidden = !t.hidden;
    $(buttonId).textContent = t.hidden ? "Show table" : "Hide table";
  });
}

// ---------- line chart selection: colour follows the topic, never its position in the list
function addLine(id) {
  if (state.lines.some((l) => l.id === id)) return;
  if (state.lines.length === LINE_SLOTS.length) state.lines.shift();
  const used = new Set(state.lines.map((l) => l.slot));
  const slot = [0, 1, 2].find((s) => !used.has(s));
  state.lines.push({ id, slot });
}

function drawLines() {
  const { years } = state.topics;
  const ordered = [...state.lines].sort((a, b) => a.slot - b.slot);
  const series = ordered.map((l) => ({ ...state.topicById.get(l.id), slot: l.slot }));
  shareLines($("lines"), years, series, { tooltip }); // each series carries its own colour slot
  const ys = years.filter((y) => y >= 2012);
  table($("lines-table"), ["Year", ...series.map((s) => s.label)],
    ys.map((y) => [String(y), ...series.map((s) => pct(s.share[years.indexOf(y)], 2))]), series.map((_, i) => i + 1));
}

// ---------- topic panel
function selectTopic(id) {
  const t = state.topicById.get(id);
  if (!t) return;
  state.map.setTopic(id);
  addLine(id);
  drawLines();
  const area = state.topics.areas.find((a) => a.id === t.area);
  $("topic-title").textContent = t.label;
  $("topic-meta").textContent = `${t.size.toLocaleString()} papers · area: ${area?.label ?? "–"}`;
  $("topic-keywords").innerHTML = t.keywords.map((k) => `<span class="chip">${escapeHtml(k)}</span>`).join("");
  sparkline($("topic-spark"), state.topics.years, t.share);
  $("topic-examples").innerHTML = t.examples.map((p) =>
    `<li><a href="https://arxiv.org/abs/${p.id}" target="_blank" rel="noopener">${escapeHtml(p.title)}</a> <span class="meta">${p.year}</span></li>`).join("");
}

// ---------- search (runs in a web worker)
function initSearch() {
  const worker = new Worker(new URL("./search-worker.js", import.meta.url), { type: "module" });
  const status = $("search-status");
  const button = $("search-button");
  let ready = false, pending = null;

  worker.onmessage = async (e) => {
    const m = e.data;
    if (m.type === "progress") status.textContent = m.text;
    if (m.type === "ready") {
      ready = true;
      status.textContent = `Ready: searching ${m.n.toLocaleString()} papers in your browser.`;
      if (pending) run(pending);
    }
    if (m.type === "error") status.textContent = `Search error: ${m.text}`;
    if (m.type === "results") {
      button.disabled = false;
      if (!state.searchMeta) state.searchMeta = await getJSON("search_meta.json");
      showResults(m.idx.filter((i) => i >= 0), m.ms);
    }
  };

  let started = false;
  const start = () => {
    if (started) return;
    started = true;
    status.textContent = "Loading search model (~35 MB, once)…";
    worker.postMessage({ type: "init", base: new URL(BASE, location.href).href });
    getJSON("search_meta.json").then((m) => (state.searchMeta = m));
  };
  $("search-input").addEventListener("focus", start, { once: true });

  const run = (q) => {
    button.disabled = true;
    status.textContent = "Searching…";
    worker.postMessage({ type: "search", query: q, k: 20 });
  };
  $("search-form").addEventListener("submit", (ev) => {
    ev.preventDefault();
    const q = $("search-input").value.trim();
    if (!q) return;
    start();
    if (ready) run(q);
    else { pending = q; button.disabled = true; }
  });
}

function showResults(idx, ms) {
  const m = state.searchMeta;
  $("search-status").textContent = `Top ${idx.length} of ${state.topics.n_papers.toLocaleString()} papers in ${ms} ms, ranked by meaning. Orange dots on the map.`;
  $("results").hidden = false;
  $("result-list").innerHTML = idx.map((i) => {
    const t = state.topicById.get(state.topicOf[i]);
    return `<li><a href="https://arxiv.org/abs/${m.id[i]}" target="_blank" rel="noopener">${escapeHtml(m.title[i])}</a>
      <div class="meta">${m.year[i]} · <a href="#" data-topic="${t?.id}">${escapeHtml(t?.label ?? "")}</a></div></li>`;
  }).join("");
  $("result-list").querySelectorAll("a[data-topic]").forEach((a) =>
    a.addEventListener("click", (ev) => { ev.preventDefault(); selectTopic(Number(a.dataset.topic)); }));
  state.map.setHits(idx);
}

// ---------- saved RAG answers
const QA_SHOWN = 3; // the rest sit behind "Show more" so the page doesn't run on forever

async function loadQA() {
  const qa = await getJSON("rag_examples.json");
  if (!qa?.length) {
    $("qa").innerHTML = `<p class="card-sub">Examples will appear here after the evaluation run.</p>`;
    return;
  }
  const items = qa.map((item, k) => {
    const answer = escapeHtml(item.answer).replace(/\[(\d+)\]/g, (s, n) => {
      const src = item.sources[n - 1];
      return src ? `<a href="https://arxiv.org/abs/${src.id}" target="_blank" rel="noopener" title="${escapeHtml(src.title)}">[${n}]</a>` : s;
    });
    const sources = item.sources.map((s, i) => item.cited.includes(i + 1)
      ? `<li value="${i + 1}"><a href="https://arxiv.org/abs/${s.id}" target="_blank" rel="noopener">${escapeHtml(s.title)}</a> (${s.year})</li>` : "").join("");
    return `<div class="qa-item"${k >= QA_SHOWN ? " hidden" : ""}><p class="qa-q">${escapeHtml(item.question)}</p><p class="qa-a">${answer}</p><ol class="qa-sources">${sources}</ol></div>`;
  }).join("");
  const more = qa.length > QA_SHOWN ? `<button type="button" class="link-button qa-more" id="qa-more">Show ${qa.length - QA_SHOWN} more questions</button>` : "";
  $("qa").innerHTML = items + more;
  $("qa-more")?.addEventListener("click", (ev) => {
    $("qa").querySelectorAll(".qa-item[hidden]").forEach((a) => (a.hidden = false));
    ev.target.remove();
  });
}

architecture($("arch"), $("arch-detail"));

main().catch((err) => {
  $("subtitle").textContent = `Could not load data: ${err.message}`;
  console.error(err);
});
