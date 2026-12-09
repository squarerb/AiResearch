// Read a CSS custom property from the chart root and return it as [r, g, b, a] (0-255) for deck.gl.
const probe = document.createElement("span");

export function cssColor(name) {
  const root = document.querySelector(".viz-root");
  if (!probe.isConnected) root.appendChild(probe);
  probe.style.color = `var(${name})`;
  const m = getComputedStyle(probe).color.match(/[\d.]+/g).map(Number);
  return [m[0], m[1], m[2], m.length > 3 ? Math.round(m[3] * 255) : 255];
}

export function escapeHtml(s) {
  return String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
}

export const pct = (v, digits = 1) => `${(v * 100).toFixed(digits)}%`;
