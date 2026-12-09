// Hand-built SVG charts (d3 only for scales and line paths).
// Mark specs: thin bars with a 4px rounded data-end and a square baseline end, 2px lines, 8px markers,
// hairline grid; hover tooltip + crosshair; values always also available in a table view.
import { scaleLinear, scaleBand } from "d3-scale";
import { line as d3line } from "d3-shape";
import { max } from "d3-array";
import { escapeHtml, pct } from "./util.js";

const SVGNS = "http://www.w3.org/2000/svg";
export const LINE_SLOTS = ["--series-1", "--series-2", "--series-3"];

function svg(width, height) {
  const s = document.createElementNS(SVGNS, "svg");
  s.setAttribute("viewBox", `0 0 ${width} ${height}`);
  // natural size (so 12px text stays 12px), shrinking only on narrow screens
  s.setAttribute("width", width);
  s.style.maxWidth = "100%";
  s.style.height = "auto";
  s.style.display = "block";
  s.style.overflow = "visible";
  return s;
}

function el(tag, attrs = {}, parent) {
  const e = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (parent) parent.appendChild(e);
  return e;
}

// Bar with a 4px rounded end at the value side and a square end at the baseline.
function barPath(x0, x1, y, h, r = 4) {
  const w = x1 - x0;
  const rr = Math.min(r, w, h / 2);
  return `M${x0},${y}H${x1 - rr}Q${x1},${y} ${x1},${y + rr}V${y + h - rr}Q${x1},${y + h} ${x1 - rr},${y + h}H${x0}Z`;
}

const fmtPct = (t) => `${+(t * 100).toFixed(1)}%`; // 2.5% stays 2.5%, 2% stays 2%
const trunc = (s, n) => (s.length > n ? s.slice(0, n - 1) + "…" : s);

/** Ranked horizontal bars of % change in share. One series per chart, so one colour and no legend. */
export function growthBars(container, rows, { colorVar, onPick, tooltip }) {
  container.innerHTML = "";
  if (!rows.length) {
    container.innerHTML = `<p class="card-sub">Not enough papers in these years to compare.</p>`;
    return;
  }
  const W = 520, rowH = 26, labelW = 230, padR = 56;
  const H = rows.length * rowH + 22;
  const s = svg(W, H);
  const x = scaleLinear().domain([0, max(rows, (r) => Math.abs(r.change)) || 1]).nice().range([labelW, W - padR]);
  const y = scaleBand().domain(rows.map((r) => r.id)).range([0, rows.length * rowH]).paddingInner(0.3);

  for (const t of x.ticks(4)) {
    el("line", { x1: x(t), x2: x(t), y1: 0, y2: rows.length * rowH, stroke: "var(--grid)", "stroke-width": 1 }, s);
    el("text", { x: x(t), y: rows.length * rowH + 16, "text-anchor": "middle" }, s).textContent = `${t >= 0 ? "" : "−"}${Math.abs(t * 100).toFixed(0)}%`;
  }
  el("line", { x1: labelW, x2: labelW, y1: 0, y2: rows.length * rowH, stroke: "var(--axis)", "stroke-width": 1 }, s);

  rows.forEach((r, i) => {
    const g = el("g", { class: "bar-row", tabindex: 0, role: "button", "aria-label": `${r.label}: ${fmtChange(r.change)}` }, s);
    el("rect", { class: "hit", x: 0, y: y(r.id) - 4, width: W, height: y.bandwidth() + 8, fill: "transparent", rx: 4 }, g);
    el("text", { x: labelW - 8, y: y(r.id) + y.bandwidth() / 2 + 4, "text-anchor": "end", class: "label-primary" }, g).textContent = trunc(r.label, 34);
    el("path", { d: barPath(labelW, Math.max(labelW + 2, x(Math.abs(r.change))), y(r.id), y.bandwidth()), fill: `var(${colorVar})` }, g);
    if (i === 0) {
      el("text", { x: x(Math.abs(r.change)) + 6, y: y(r.id) + y.bandwidth() / 2 + 4 }, g).textContent = fmtChange(r.change);
    }
    const show = (ev) => tooltip.show(ev, `<strong>${escapeHtml(r.label)}</strong><div class="muted">${fmtChange(r.change)} share · ${pct(r.base, 2)} → ${pct(r.recent, 2)} of AI papers</div>`);
    g.addEventListener("mousemove", show);
    g.addEventListener("mouseleave", () => tooltip.hide());
    g.addEventListener("focus", (ev) => tooltip.showAt(g, `<strong>${escapeHtml(r.label)}</strong><div class="muted">${fmtChange(r.change)}</div>`));
    g.addEventListener("blur", () => tooltip.hide());
    g.addEventListener("click", () => onPick(r.id));
    g.addEventListener("keydown", (ev) => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); onPick(r.id); } });
  });
  container.appendChild(s);
}

export function fmtChange(c) {
  return `${c >= 0 ? "+" : "−"}${Math.abs(c * 100).toFixed(0)}%`;
}

/** Share of each year's papers, up to 3 topics. Direct labels at line ends + legend-free (all named). */
export function shareLines(container, years, series, { tooltip, firstYear = 2012 }) {
  container.innerHTML = "";
  if (!series.length) {
    container.innerHTML = `<p class="card-sub">Pick a topic to see its share over time.</p>`;
    return;
  }
  const start = years.indexOf(firstYear);
  const ys = years.slice(start);
  const W = 960, H = 300, m = { l: 44, r: 200, t: 12, b: 26 };
  const s = svg(W, H);
  const x = scaleLinear().domain([ys[0], ys[ys.length - 1]]).range([m.l, W - m.r]);
  const yMax = max(series.flatMap((sr) => sr.share.slice(start))) || 0.01;
  const y = scaleLinear().domain([0, yMax]).nice().range([H - m.b, m.t]);

  for (const t of y.ticks(5)) {
    el("line", { x1: m.l, x2: W - m.r, y1: y(t), y2: y(t), stroke: t === 0 ? "var(--axis)" : "var(--grid)", "stroke-width": 1 }, s);
    el("text", { x: m.l - 6, y: y(t) + 4, "text-anchor": "end" }, s).textContent = fmtPct(t);
  }
  for (const yr of ys.filter((v) => v % 2 === 0)) {
    el("text", { x: x(yr), y: H - 6, "text-anchor": "middle" }, s).textContent = yr;
  }

  const ends = [];
  series.forEach((sr, i) => {
    const pts = ys.map((yr, j) => [x(yr), y(sr.share[start + j])]);
    el("path", { d: d3line()(pts), fill: "none", stroke: `var(${LINE_SLOTS[sr.slot ?? i]})`, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }, s);
    ends.push({ y: pts[pts.length - 1][1], label: sr.label, i: sr.slot ?? i });
  });
  // end labels, nudged apart so they never overlap
  ends.sort((a, b) => a.y - b.y);
  for (let k = 1; k < ends.length; k++) if (ends[k].y - ends[k - 1].y < 16) ends[k].y = ends[k - 1].y + 16;
  for (const e of ends) {
    el("circle", { cx: W - m.r + 8, cy: e.y - 4, r: 4, fill: `var(${LINE_SLOTS[e.i]})` }, s);
    el("text", { x: W - m.r + 16, y: e.y, class: "label-primary" }, s).textContent = trunc(e.label, 28);
  }

  // crosshair + tooltip
  const cross = el("line", { y1: m.t, y2: H - m.b, stroke: "var(--axis)", "stroke-width": 1, visibility: "hidden" }, s);
  const dots = series.map((sr, i) => el("circle", { r: 4, fill: `var(${LINE_SLOTS[sr.slot ?? i]})`, stroke: "var(--surface-1)", "stroke-width": 2, visibility: "hidden" }, s));
  const hit = el("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, fill: "transparent" }, s);
  hit.addEventListener("mousemove", (ev) => {
    const box = s.getBoundingClientRect();
    const px = ((ev.clientX - box.left) / box.width) * W;
    const yr = Math.round(x.invert(px));
    const j = ys.indexOf(Math.max(ys[0], Math.min(ys[ys.length - 1], yr)));
    const cx = x(ys[j]);
    cross.setAttribute("x1", cx); cross.setAttribute("x2", cx); cross.setAttribute("visibility", "visible");
    series.forEach((sr, i) => {
      dots[i].setAttribute("cx", cx); dots[i].setAttribute("cy", y(sr.share[start + j])); dots[i].setAttribute("visibility", "visible");
    });
    tooltip.show(ev, `<strong>${ys[j]}</strong>` + series.map((sr, i) =>
      `<div><i class="swatch" style="background:var(${LINE_SLOTS[sr.slot ?? i]})"></i>${escapeHtml(trunc(sr.label, 36))}: ${pct(sr.share[start + j], 2)} <span class="muted">(${sr.count[start + j].toLocaleString()} papers)</span></div>`).join(""));
  });
  hit.addEventListener("mouseleave", () => {
    cross.setAttribute("visibility", "hidden");
    dots.forEach((d) => d.setAttribute("visibility", "hidden"));
    tooltip.hide();
  });
  container.appendChild(s);
}

/** Small single-series trend in the topic panel (one series: no legend). */
export function sparkline(container, years, share, firstYear = 2012) {
  container.innerHTML = "";
  const start = years.indexOf(firstYear);
  const ys = years.slice(start), vs = share.slice(start);
  const W = 320, H = 90, m = { l: 34, r: 8, t: 8, b: 18 };
  const s = svg(W, H);
  const x = scaleLinear().domain([ys[0], ys[ys.length - 1]]).range([m.l, W - m.r]);
  const y = scaleLinear().domain([0, max(vs) || 0.01]).nice(3).range([H - m.b, m.t]);
  for (const t of y.ticks(3)) {
    el("line", { x1: m.l, x2: W - m.r, y1: y(t), y2: y(t), stroke: t === 0 ? "var(--axis)" : "var(--grid)" }, s);
    el("text", { x: m.l - 4, y: y(t) + 4, "text-anchor": "end", style: "font-size:10px" }, s).textContent = fmtPct(t);
  }
  el("text", { x: m.l, y: H - 2, style: "font-size:10px" }, s).textContent = ys[0];
  el("text", { x: W - m.r, y: H - 2, "text-anchor": "end", style: "font-size:10px" }, s).textContent = ys[ys.length - 1];
  el("path", { d: d3line()(ys.map((yr, j) => [x(yr), y(vs[j])])), fill: "none", stroke: "var(--series-1)", "stroke-width": 2 }, s);
  container.appendChild(s);
}

export function table(container, head, rows, numCols = []) {
  const th = head.map((h, i) => `<th class="${numCols.includes(i) ? "num" : ""}">${escapeHtml(h)}</th>`).join("");
  const tr = rows.map((r) => `<tr>${r.map((c, i) => `<td class="${numCols.includes(i) ? "num" : ""}">${escapeHtml(c)}</td>`).join("")}</tr>`).join("");
  container.innerHTML = `<table class="data"><thead><tr>${th}</tr></thead><tbody>${tr}</tbody></table>`;
}

/** One shared floating tooltip for the SVG charts. */
export function makeTooltip() {
  const tip = document.createElement("div");
  tip.className = "tooltip";
  tip.style.position = "fixed";
  tip.hidden = true;
  document.querySelector(".viz-root").appendChild(tip);
  return {
    show(ev, html) {
      tip.innerHTML = html;
      tip.hidden = false;
      const x = Math.min(ev.clientX + 14, window.innerWidth - tip.offsetWidth - 8);
      tip.style.left = `${x}px`;
      tip.style.top = `${ev.clientY + 14}px`;
    },
    showAt(node, html) {
      const b = node.getBoundingClientRect();
      this.show({ clientX: b.left + b.width / 2, clientY: b.bottom }, html);
    },
    hide() { tip.hidden = true; },
  };
}
