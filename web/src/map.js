// The zoomable map: every sampled paper is a dot shaded by publication year (one-hue ordinal ramp, older =
// closer to the surface, newer = stronger), so the newest research areas stand out. A selected topic dims
// everything else and is drawn in the primary ink on top; search results are orange with a surface ring.
// Zoomed out, the broad areas are labelled; zoomed in, the individual topics.
import { Deck, OrthographicView } from "@deck.gl/core";
import { ScatterplotLayer, TextLayer } from "@deck.gl/layers";
import { cssColor } from "./util.js";

const TOPIC_LABEL_ZOOM = 1.2; // zoom levels above the initial view at which topic labels replace area labels

export class TopicMap {
  constructor(el, tooltipEl, data, { onPickTopic }) {
    this.el = el;
    this.tooltipEl = tooltipEl;
    this.d = data;
    this.onPickTopic = onPickTopic;
    this.selectedTopic = null;
    this.hits = [];

    const sample = data.sample;
    const pos = new Float32Array(sample.length * 2);
    for (let i = 0; i < sample.length; i++) {
      pos[2 * i] = data.coords[2 * sample[i]];
      pos[2 * i + 1] = data.coords[2 * sample[i] + 1];
    }
    this.samplePos = pos;
    // year bucket per drawn dot, matching the --year-1..5 steps in style.css
    this.yearBin = Uint8Array.from(data.titles.year, (y) => (y <= 2017 ? 0 : y <= 2020 ? 1 : y <= 2022 ? 2 : y <= 2024 ? 3 : 4));

    const [x0, y0, x1, y1] = data.topics.bounds;
    const { width, height } = el.getBoundingClientRect();
    this.baseZoom = Math.log2(Math.min(width / (x1 - x0), height / (y1 - y0)) * 0.92);
    this.viewState = { target: [(x0 + x1) / 2, (y0 + y1) / 2, 0], zoom: this.baseZoom, minZoom: this.baseZoom - 1, maxZoom: this.baseZoom + 7 };

    this.deck = new Deck({
      parent: el,
      views: new OrthographicView({ flipY: true }),
      initialViewState: this.viewState,
      controller: { doubleClickZoom: true, scrollZoom: { smooth: true } },
      onViewStateChange: ({ viewState }) => {
        this.viewState = viewState;
        // labels are decluttered for the current zoom, so re-place them (at most once per frame)
        if (!this.frame) this.frame = requestAnimationFrame(() => { this.frame = null; this.render(); });
      },
      onHover: (info) => this.hover(info),
      onClick: (info) => {
        if (info.layer?.id === "papers" || info.layer?.id === "topic") {
          const paper = info.layer.id === "papers" ? sample[info.index] : this.topicIdx[info.index];
          this.onPickTopic(data.topicOf[paper]);
        } else if (info.layer?.id === "hits") {
          this.onPickTopic(data.topicOf[this.hits[info.index]]);
        }
      },
      getCursor: ({ isHovering, isDragging }) => (isDragging ? "grabbing" : isHovering ? "pointer" : "grab"),
    });
    this.render();
  }

  setTopic(t) {
    this.selectedTopic = t;
    this.render();
  }

  setHits(paperIdx) {
    this.hits = paperIdx;
    this.render();
  }

  // Keep the most important labels (selected topic, then biggest) whose on-screen boxes don't overlap.
  declutter(labels, fontPx) {
    const { width, height } = this.el.getBoundingClientRect();
    const scale = 2 ** this.viewState.zoom;
    const [cx, cy] = this.viewState.target;
    const boxes = [];
    return [...labels].sort((a, b) => b.size - a.size).filter((l) => {
      const x = (l.xy[0] - cx) * scale + width / 2;
      const y = (l.xy[1] - cy) * scale + height / 2;
      const w = l.text.length * fontPx * 0.58 + 8, h = fontPx + 6;
      const box = [x - w / 2, y - h / 2, x + w / 2, y + h / 2];
      if (box[2] < 0 || box[0] > width || box[3] < 0 || box[1] > height) return false;
      if (boxes.some((b) => box[0] < b[2] && box[2] > b[0] && box[1] < b[3] && box[3] > b[1])) return false;
      boxes.push(box);
      return true;
    });
  }

  hover(info) {
    const tip = this.tooltipEl;
    if (!info.picked || !["papers", "topic", "hits"].includes(info.layer?.id)) {
      tip.hidden = true;
      return;
    }
    let title, year, paper;
    if (info.layer.id === "hits") {
      paper = this.hits[info.index];
      const m = this.d.searchMeta;
      title = m?.title[paper];
      year = m?.year[paper];
    } else {
      const s = info.layer.id === "papers" ? info.index : this.topicSampleRow[info.index];
      paper = this.d.sample[s];
      title = this.d.titles.title[s];
      year = this.d.titles.year[s];
    }
    const topic = this.d.topicById.get(this.d.topicOf[paper]);
    tip.innerHTML = `<div>${escapeHtml(title ?? "")}</div><div class="muted">${year ?? ""} · ${escapeHtml(topic?.label ?? "")}</div>`;
    tip.hidden = false;
    const box = this.el.getBoundingClientRect();
    const parent = this.el.offsetParent.getBoundingClientRect();
    const x = info.x + box.left - parent.left + 14;
    const y = info.y + box.top - parent.top + 14;
    tip.style.left = `${Math.min(x, box.right - parent.left - 330)}px`;
    tip.style.top = `${y}px`;
  }

  // RGBA per dot. Rebuilt only when the theme or "is a topic selected" changes, not on every pan/zoom frame.
  dotColors(dimmed) {
    const steps = [1, 2, 3, 4, 5].map((i) => cssColor(`--year-${i}`));
    const key = steps.join("|") + dimmed;
    if (this.colorKey === key) return this.colors;
    const alpha = dimmed ? 60 : 170;
    const c = new Uint8Array(this.yearBin.length * 4);
    for (let i = 0; i < this.yearBin.length; i++) {
      const s = steps[this.yearBin[i]];
      c[4 * i] = s[0]; c[4 * i + 1] = s[1]; c[4 * i + 2] = s[2]; c[4 * i + 3] = alpha;
    }
    this.colorKey = key;
    this.colors = c;
    return c;
  }

  render() {
    const d = this.d;
    const orange = cssColor("--series-2");
    const surface = cssColor("--surface-1");
    const ink = cssColor("--text-primary");
    const inkMuted = cssColor("--text-secondary");

    // indices (into the sample) of the selected topic's dots
    const sel = this.selectedTopic;
    const colors = this.dotColors(sel != null);
    const rows = [];
    if (sel != null) for (let i = 0; i < d.sample.length; i++) if (d.topicOf[d.sample[i]] === sel) rows.push(i);
    this.topicSampleRow = rows;
    this.topicIdx = rows.map((r) => d.sample[r]);
    const topicPos = new Float32Array(rows.length * 2);
    rows.forEach((r, j) => { topicPos[2 * j] = this.samplePos[2 * r]; topicPos[2 * j + 1] = this.samplePos[2 * r + 1]; });

    const zoomedIn = this.viewState.zoom > this.baseZoom + TOPIC_LABEL_ZOOM;
    const labels = zoomedIn
      ? d.topics.topics.map((t) => ({ text: t.label, xy: t.xy, strong: t.id === sel, size: t.id === sel ? 1e9 : t.size }))
      : d.topics.areas.map((a) => ({ text: a.label, xy: a.xy, strong: false, size: a.size }));
    const shown = this.declutter(labels, zoomedIn ? 12 : 13);

    this.deck.setProps({
      layers: [
        new ScatterplotLayer({
          id: "papers",
          data: { length: d.sample.length, attributes: {
            getPosition: { value: this.samplePos, size: 2 },
            getFillColor: { value: colors, size: 4, normalized: true },
          } },
          radiusUnits: "pixels", getRadius: 1.4, radiusMinPixels: 1, pickable: true,
        }),
        new ScatterplotLayer({
          id: "topic",
          data: { length: rows.length, attributes: { getPosition: { value: topicPos, size: 2 } } },
          radiusUnits: "pixels", getRadius: 2.2, getFillColor: [...ink.slice(0, 3), 220], pickable: true,
          updateTriggers: { getFillColor: ink.join() },
        }),
        new ScatterplotLayer({
          id: "hits",
          data: this.hits.map((p) => [d.coords[2 * p], d.coords[2 * p + 1]]),
          getPosition: (xy) => xy,
          radiusUnits: "pixels", getRadius: 5, stroked: true, lineWidthUnits: "pixels", getLineWidth: 2,
          getFillColor: orange, getLineColor: surface, pickable: true,
          updateTriggers: { getFillColor: orange.join(), getLineColor: surface.join() },
        }),
        new TextLayer({
          id: "labels",
          data: shown,
          getPosition: (l) => l.xy,
          getText: (l) => l.text,
          getSize: zoomedIn ? 12 : 13,
          getColor: (l) => (l.strong ? ink : zoomedIn ? inkMuted : ink),
          fontFamily: "system-ui, -apple-system, Segoe UI, sans-serif",
          fontWeight: 600,
          outlineWidth: 6, outlineColor: [...surface.slice(0, 3), 240], fontSettings: { sdf: true },
          characterSet: "auto",
          updateTriggers: { getColor: [ink.join(), sel, zoomedIn] },
        }),
      ],
    });
  }
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
}
