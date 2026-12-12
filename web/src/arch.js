// "How it works": a clickable diagram of the whole system. Top lane runs once on a laptop, bottom lane is
// what this website does in the visitor's browser. Clicking a stage (or using the arrow keys / Next) shows
// what it does, its real numbers and the file that implements it.

const SVGNS = "http://www.w3.org/2000/svg";
const REPO = "https://github.com/squarerb/AiResearch/blob/main/";
const W = 130, H = 56; // node size in viewBox units

const NODES = [
  { id: "arxiv", x: 10, y: 60, title: "arXiv dump", sub: "3.3M papers",
    text: "The arXiv metadata snapshot from Kaggle: title, abstract, authors, categories and dates for every paper on arXiv. It's a one-off download, so the site covers papers up to 3 Dec 2026.",
    stats: ["3,283,256 papers", "one JSON line each"], file: null },
  { id: "filter", x: 180, y: 60, title: "Filter + clean", sub: "660k AI/ML papers",
    text: "Keeps papers listed in any AI/ML category (cs.AI, cs.LG, cs.CL, cs.CV, cs.NE, cs.MA, stat.ML), and drops withdrawn papers and abstracts that are too short to be useful.",
    stats: ["659,961 kept", "547 withdrawn dropped", "~20 s"], file: "src/pipeline/filter_clean.py" },
  { id: "embed", x: 350, y: 60, title: "Embed abstracts", sub: "bge-small, 384-d",
    text: "A small open-source model turns every abstract into 384 numbers (an embedding), so papers about similar things get similar numbers. Everything after this step works on these vectors.",
    stats: ["384 numbers per paper", "~1 h on a Mac GPU", "checkpointed in chunks"], file: "src/pipeline/embed.py" },
  { id: "topics", x: 350, y: 150, title: "Topics + map", sub: "150 topics · 20 areas",
    text: "k-means groups the embeddings into 150 topics, and those are grouped again into 20 broad areas. Keywords come from c-TF-IDF; a local LLM drafted the names, which I then fixed by hand. UMAP squashes everything to 2-D for the map.",
    stats: ["150 topics", "20 areas", "UMAP fitted on 120k papers"], file: "src/pipeline/topics.py" },
  { id: "index", x: 520, y: 60, title: "Search index", sub: "vectors + keywords",
    text: "LanceDB keeps the index as plain files on disk, with no server. It holds a vector index for meaning-based search and a full-text index for exact words like “LoRA”.",
    stats: ["IVF-PQ: 93.7% recall@10", "BM25 on title + abstract"], file: "src/pipeline/build_index.py" },
  { id: "hybrid", x: 690, y: 60, title: "Hybrid search", sub: "RRF + reranker",
    text: "Runs keyword and vector search and merges the two rankings with Reciprocal Rank Fusion. A cross-encoder then re-scores the top 20. On its own the reranker made results worse; blended back in, it gave the best results.",
    stats: ["Hit@10: 65%", "keyword alone: 49%", "~0.4 s per query"], file: "src/search.py" },
  { id: "rag", x: 860, y: 60, title: "RAG answers", sub: "Qwen3 4B via Ollama",
    text: "The 6 best-matching abstracts go to a small local LLM, which has to answer only from them and cite each claim as [1], [2]. Citations to papers it wasn't given get flagged.",
    stats: ["top 6 papers", "100% valid citations", "runs offline"], file: "src/rag.py" },
  { id: "evals", x: 690, y: 150, title: "Evals", sub: "search + faithfulness",
    text: "300 test questions check whether search finds the right paper. Every cited sentence in the answers is checked against its sources. The model grading itself said 92.5% supported; a stronger judge said 73%. After fixes: 76% supported, 1.9% unsupported.",
    stats: ["300 search questions", "25 RAG questions", "5/5 off-topic declined"], file: "evals/RESULTS.md" },
  { id: "static", x: 350, y: 255, title: "Static data files", sub: "map, trends, vectors", lane: "browser",
    text: "One export step packs everything the site needs into plain files, so GitHub Pages can host it for free. Each paper's embedding is squeezed to 1 bit per number: 48 bytes a paper, 32× smaller.",
    stats: ["150k map dots", "32 MB search index", "no server"], file: "src/pipeline/export_web.py" },
  { id: "map", x: 560, y: 236, h: 44, title: "Map + charts", sub: "deck.gl, SVG", lane: "browser",
    text: "The map draws 150k sampled papers with WebGL (deck.gl), labelled by area or topic depending on zoom. The trend charts are hand-drawn SVG.",
    stats: ["150k dots", "light + dark themes"], file: "web/src/map.js" },
  { id: "search", x: 560, y: 290, h: 44, title: "In-browser search", sub: "transformers.js", lane: "browser",
    text: "Your query is embedded right in this page by the same bge-small model, in a background worker, then scored against all 660k papers' 1-bit vectors. Nothing is sent to a server. It's simpler than the laptop version.",
    stats: ["all 659,961 papers", "Hit@10: 42%", "~0.6 s"], file: "web/src/search-worker.js" },
  { id: "saved", x: 860, y: 263, h: 44, title: "Saved answers", sub: "“Ask the papers”", lane: "browser",
    text: "A 4B LLM is too big to run on a web page, so the answers in “Ask the papers” are real outputs saved during the eval run, sources included.",
    stats: ["generated offline", "same pipeline as rag.py"], file: "evals/eval_rag.py" },
];

// [from, to, side]: "r" = right edge -> left edge, "d" = bottom -> top, "l" = bottom -> right edge
const EDGES = [
  ["arxiv", "filter", "r"], ["filter", "embed", "r"], ["embed", "index", "r"], ["index", "hybrid", "r"],
  ["hybrid", "rag", "r"], ["embed", "topics", "d"], ["hybrid", "evals", "d"], ["rag", "evals", "l"],
  ["topics", "static", "d"], ["static", "map", "r"], ["static", "search", "r"], ["rag", "saved", "d"],
];

function el(tag, attrs = {}, parent) {
  const e = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (parent) parent.appendChild(e);
  return e;
}

const nodeById = new Map(NODES.map((n) => [n.id, { ...n, h: n.h ?? H }]));

function edgePath(a, b, side) {
  if (side === "r") {
    const x0 = a.x + W, y0 = a.y + a.h / 2, x1 = b.x, y1 = b.y + b.h / 2;
    const mx = (x0 + x1) / 2;
    return y0 === y1 ? `M${x0},${y0}H${x1 - 2}` : `M${x0},${y0}C${mx},${y0} ${mx},${y1} ${x1 - 2},${y1}`;
  }
  if (side === "l") {
    const x0 = a.x + W / 2, y0 = a.y + a.h, x1 = b.x + W, y1 = b.y + b.h / 2;
    return `M${x0},${y0}C${x0},${y1} ${x0},${y1} ${x1 + 2},${y1}`;
  }
  const x0 = a.x + W / 2, y0 = a.y + a.h;
  const x1 = b.x + W / 2, y1 = b.y;
  if (x0 === x1) return `M${x0},${y0}V${y1 - 2}`;
  const my = (y0 + y1) / 2;
  return `M${x0},${y0}C${x0},${my} ${x1},${my} ${x1},${y1 - 2}`;
}

export function architecture(container, detail) {
  const s = el("svg", { viewBox: "0 0 1000 345", role: "group", "aria-label": "System diagram" });
  s.classList.add("arch-svg");
  const defs = el("defs", {}, s);
  for (const [id, cls] of [["arch-arrow", "arch-arrowhead"], ["arch-arrow-on", "arch-arrowhead on"]]) {
    const m = el("marker", { id, viewBox: "0 0 10 10", refX: 8, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto-start-reverse" }, defs);
    el("path", { d: "M0,0L10,5L0,10z", class: cls }, m);
  }

  // lanes
  el("rect", { x: 0, y: 22, width: 1000, height: 196, rx: 12, class: "arch-lane" }, s);
  el("rect", { x: 0, y: 226, width: 1000, height: 118, rx: 12, class: "arch-lane browser" }, s);
  el("text", { x: 12, y: 42, class: "arch-lane-label" }, s).textContent = "RUNS ONCE ON MY LAPTOP";
  el("text", { x: 12, y: 246, class: "arch-lane-label" }, s).textContent = "RUNS IN YOUR BROWSER";

  const edgeEls = EDGES.map(([f, t, side]) => {
    const p = el("path", { d: edgePath(nodeById.get(f), nodeById.get(t), side), class: "arch-edge", "marker-end": "url(#arch-arrow)" }, s);
    return { f, t, p };
  });

  const order = NODES.map((n) => n.id);
  const nodeEls = new Map();
  for (const id of order) {
    const n = nodeById.get(id);
    const g = el("g", { class: "arch-node", tabindex: 0, role: "button", "aria-label": `${n.title}: ${n.sub}` }, s);
    el("rect", { x: n.x, y: n.y, width: W, height: n.h, rx: 9 }, g);
    const cy = n.y + n.h / 2;
    el("text", { x: n.x + W / 2, y: cy - 3, class: "arch-title" }, g).textContent = n.title;
    el("text", { x: n.x + W / 2, y: cy + 13, class: "arch-sub" }, g).textContent = n.sub;
    g.addEventListener("click", () => select(id));
    g.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); select(id); }
      if (ev.key === "ArrowRight" || ev.key === "ArrowDown") { ev.preventDefault(); step(1, true); }
      if (ev.key === "ArrowLeft" || ev.key === "ArrowUp") { ev.preventDefault(); step(-1, true); }
    });
    nodeEls.set(id, g);
  }
  container.replaceChildren(s);

  let current = null;
  function step(d, focus) {
    const i = (order.indexOf(current) + d + order.length) % order.length;
    select(order[i]);
    if (focus) nodeEls.get(order[i]).focus();
  }

  function select(id) {
    current = id;
    const n = nodeById.get(id);
    for (const [nid, g] of nodeEls) g.classList.toggle("on", nid === id);
    for (const e of edgeEls) {
      const on = e.f === id || e.t === id;
      e.p.classList.toggle("on", on);
      e.p.setAttribute("marker-end", on ? "url(#arch-arrow-on)" : "url(#arch-arrow)");
    }
    const idx = order.indexOf(id) + 1;
    const file = n.file ? `<a class="arch-file" href="${REPO}${n.file}" target="_blank" rel="noopener">${n.file}</a>` : "";
    detail.innerHTML = `
      <div class="arch-detail-head">
        <span class="arch-step">Step ${idx} of ${order.length} · ${n.lane === "browser" ? "in your browser" : "on my laptop"}</span>
        <div class="arch-nav">
          <button type="button" class="link-button" data-d="-1" aria-label="Previous stage">←</button>
          <button type="button" class="link-button" data-d="1" aria-label="Next stage">Next →</button>
        </div>
      </div>
      <h3 class="arch-detail-title">${n.title}</h3>
      <p class="arch-text">${n.text}</p>
      <div class="chips">${n.stats.map((t) => `<span class="chip">${t}</span>`).join("")}</div>
      ${file}`;
    detail.querySelectorAll("button[data-d]").forEach((b) => b.addEventListener("click", () => step(Number(b.dataset.d))));
  }

  select(order[0]);
}
