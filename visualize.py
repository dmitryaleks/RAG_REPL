"""Script C — embeddings DB visualiser.

Exports every chunk in the local ChromaDB collection (embeddings, documents,
metadata), projects the embedding vectors to 2D with a deterministic PCA
(numpy SVD, sign-fixed), and writes a fully self-contained interactive HTML
map (embeddings_map.html) — no server, works offline.

Explore: hover for chunk snippets, click a point for full text + its nearest
neighbours by cosine similarity, search to highlight matching chunks, toggle
source files in the legend, switch to a table view, zoom/pan the map.

Usage:
    python visualize.py [--out embeddings_map.html] [--no-open]
"""

import argparse
import json
import sys
import webbrowser
from pathlib import Path

import numpy as np

from common import PROJECT_ROOT, get_collection

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

MAX_SERIES = 8  # categorical palette slots; further sources fold into "Other"


def pca_2d(matrix: np.ndarray) -> tuple[np.ndarray, list[float]]:
    """Deterministic 2D PCA. Returns (n,2) coords and explained-variance ratios."""
    n = matrix.shape[0]
    if n == 1:
        return np.zeros((1, 2)), [0.0, 0.0]
    centered = matrix - matrix.mean(axis=0)
    _, s, vt = np.linalg.svd(centered, full_matrices=False)
    # Sign convention: flip each component so its largest-|.| loading is positive.
    for i in range(min(2, vt.shape[0])):
        if vt[i, np.abs(vt[i]).argmax()] < 0:
            vt[i] = -vt[i]
    comps = vt[:2]
    coords = centered @ comps.T
    if coords.shape[1] < 2:  # rank-1 data
        coords = np.hstack([coords, np.zeros((n, 1))])
    total = float((s**2).sum()) or 1.0
    ratios = [float(s[i] ** 2 / total) if i < len(s) else 0.0 for i in range(2)]
    return coords, ratios


DEFAULT_OUT = PROJECT_ROOT / "embeddings_map.html"


def generate(out: Path = DEFAULT_OUT, open_browser: bool = True) -> str:
    """Build the HTML map from the current DB contents. Returns a summary line."""
    try:
        collection = get_collection(create=False)
    except Exception:
        raise RuntimeError("vector DB not found — run `python ingest.py` first.")
    if collection.count() == 0:
        raise RuntimeError("vector DB is empty — add files to docs/ and run `python ingest.py`.")

    data = collection.get(include=["embeddings", "documents", "metadatas"])
    embeddings = np.asarray(data["embeddings"], dtype=np.float64)
    documents = data["documents"]
    metadatas = data["metadatas"]

    # Stable ordering: by source file, then chunk index.
    order = sorted(
        range(len(documents)),
        key=lambda i: (metadatas[i]["source"], metadatas[i]["chunk_index"]),
    )
    embeddings = embeddings[order]
    documents = [documents[i] for i in order]
    metadatas = [metadatas[i] for i in order]

    coords, variance = pca_2d(embeddings)

    sources = sorted({m["source"] for m in metadatas})
    named = sources[:MAX_SERIES]
    series_of = {s: (s if s in named else "Other") for s in sources}
    series = named + (["Other"] if len(sources) > MAX_SERIES else [])

    points = [
        {
            "x": round(float(coords[i, 0]), 4),
            "y": round(float(coords[i, 1]), 4),
            "source": metadatas[i]["source"],
            "series": series_of[metadatas[i]["source"]],
            "chunk": metadatas[i]["chunk_index"],
            "text": documents[i],
            "vec": [round(float(v), 4) for v in embeddings[i]],
        }
        for i in range(len(documents))
    ]

    payload = {
        "points": points,
        "series": series,
        "stats": {
            "files": len(sources),
            "chunks": len(points),
            "dims": int(embeddings.shape[1]),
            "var1": round(variance[0] * 100, 1),
            "var2": round(variance[1] * 100, 1),
        },
    }

    html = TEMPLATE.replace("__DATA__", json.dumps(payload, ensure_ascii=False))
    out.write_text(html, encoding="utf-8")
    if open_browser:
        webbrowser.open(out.resolve().as_uri())
    return (
        f"Wrote {out} — {len(points)} chunks from {len(sources)} file(s), "
        f"{embeddings.shape[1]}-dim vectors, PC1+PC2 explain "
        f"{variance[0] * 100 + variance[1] * 100:.1f}% of variance."
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate an interactive HTML map of the embeddings DB.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--no-open", action="store_true", help="Don't open the result in a browser")
    args = parser.parse_args()
    try:
        print(generate(out=args.out, open_browser=not args.no_open))
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Embeddings map</title>
<style>
  :root {
    --surface-1: #fcfcfb; --page: #f9f9f7;
    --ink-1: #0b0b0b; --ink-2: #52514e; --muted: #898781;
    --grid: #e1e0d9; --axis: #c3c2b7; --border: rgba(11,11,11,0.10);
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --surface-1: #1a1a19; --page: #0d0d0d;
      --ink-1: #ffffff; --ink-2: #c3c2b7; --muted: #898781;
      --grid: #2c2c2a; --axis: #383835; --border: rgba(255,255,255,0.10);
    }
  }
  * { box-sizing: border-box; margin: 0; }
  body {
    font: 14px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif;
    background: var(--page); color: var(--ink-1); height: 100vh;
    display: flex; flex-direction: column; overflow: hidden;
  }
  header { padding: 14px 20px 6px; }
  header h1 { font-size: 17px; font-weight: 650; }
  header .stats { color: var(--ink-2); font-size: 12.5px; margin-top: 2px; }
  .controls {
    display: flex; align-items: center; gap: 10px; flex-wrap: wrap;
    padding: 8px 20px;
  }
  .controls input[type="search"] {
    flex: 0 1 320px; padding: 6px 10px; font: inherit;
    background: var(--surface-1); color: var(--ink-1);
    border: 1px solid var(--border); border-radius: 6px; outline: none;
  }
  .controls input[type="search"]:focus { border-color: var(--muted); }
  #matchCount { color: var(--ink-2); font-size: 12.5px; min-width: 90px; }
  .legend { display: flex; gap: 6px; flex-wrap: wrap; }
  .chip {
    display: inline-flex; align-items: center; gap: 6px; cursor: pointer;
    padding: 3px 10px; border: 1px solid var(--border); border-radius: 999px;
    background: var(--surface-1); color: var(--ink-2); font-size: 12.5px;
    user-select: none;
  }
  .chip .dot { width: 10px; height: 10px; border-radius: 50%; }
  .chip.off { opacity: 0.38; }
  .btn {
    margin-left: auto; padding: 5px 12px; font: inherit; font-size: 12.5px;
    cursor: pointer; background: var(--surface-1); color: var(--ink-2);
    border: 1px solid var(--border); border-radius: 6px;
  }
  main { flex: 1; display: flex; gap: 12px; padding: 0 20px 16px; min-height: 0; }
  #plotWrap {
    flex: 1; position: relative; min-width: 0;
    background: var(--surface-1); border: 1px solid var(--border); border-radius: 10px;
  }
  #plot { width: 100%; height: 100%; display: block; cursor: crosshair; }
  #hint {
    position: absolute; left: 12px; bottom: 8px; color: var(--muted);
    font-size: 11.5px; pointer-events: none;
  }
  #tooltip {
    position: fixed; display: none; max-width: 340px; z-index: 10;
    background: var(--surface-1); color: var(--ink-1);
    border: 1px solid var(--border); border-radius: 8px;
    box-shadow: 0 4px 16px rgba(0,0,0,0.18);
    padding: 8px 10px; font-size: 12.5px; pointer-events: none;
  }
  #tooltip .src { display: flex; align-items: center; gap: 6px; color: var(--ink-2); }
  #tooltip .src .dot { width: 9px; height: 9px; border-radius: 50%; flex: none; }
  #tooltip .snippet { margin-top: 4px; color: var(--ink-1); }
  #panel {
    flex: 0 0 360px; overflow-y: auto; display: none;
    background: var(--surface-1); border: 1px solid var(--border);
    border-radius: 10px; padding: 14px 16px;
  }
  #panel.open { display: block; }
  #panel h2 { font-size: 13px; font-weight: 650; display: flex; align-items: center; gap: 7px; }
  #panel h2 .dot { width: 10px; height: 10px; border-radius: 50%; flex: none; }
  #panel .meta { color: var(--ink-2); font-size: 12px; margin: 2px 0 10px; }
  #panel .text {
    white-space: pre-wrap; font-size: 12.5px; color: var(--ink-1);
    border-top: 1px solid var(--grid); padding-top: 10px;
  }
  #panel h3 { font-size: 12px; font-weight: 650; color: var(--ink-2); margin: 14px 0 6px; }
  .nn {
    display: block; width: 100%; text-align: left; cursor: pointer;
    background: none; border: none; border-top: 1px solid var(--grid);
    padding: 7px 2px; font: inherit; font-size: 12px; color: var(--ink-1);
  }
  .nn:hover { background: var(--page); }
  .nn .nnhead { display: flex; align-items: center; gap: 6px; color: var(--ink-2); }
  .nn .nnhead .dot { width: 8px; height: 8px; border-radius: 50%; flex: none; }
  .nn .nnhead .sim { margin-left: auto; font-variant-numeric: tabular-nums; }
  #closePanel {
    float: right; background: none; border: none; color: var(--muted);
    font-size: 16px; cursor: pointer; padding: 0 2px;
  }
  #tableWrap {
    flex: 1; overflow: auto; display: none;
    background: var(--surface-1); border: 1px solid var(--border); border-radius: 10px;
  }
  table { border-collapse: collapse; width: 100%; font-size: 12.5px; }
  th, td { text-align: left; padding: 7px 12px; border-bottom: 1px solid var(--grid); vertical-align: top; }
  th { position: sticky; top: 0; background: var(--surface-1); color: var(--ink-2); font-weight: 600; }
  td.num { font-variant-numeric: tabular-nums; color: var(--ink-2); }
  tr.row { cursor: pointer; }
  tr.row:hover { background: var(--page); }
  tr.dim { opacity: 0.35; }
</style>
</head>
<body>
<header>
  <h1>Embeddings map — local RAG vector DB</h1>
  <div class="stats" id="stats"></div>
</header>
<div class="controls">
  <input id="search" type="search" placeholder="Search chunk text or filename…">
  <span id="matchCount"></span>
  <div class="legend" id="legend"></div>
  <button class="btn" id="viewToggle">Table view</button>
</div>
<main>
  <div id="plotWrap">
    <svg id="plot"></svg>
    <div id="hint">scroll to zoom · drag to pan · double-click to reset · click a point for details</div>
  </div>
  <div id="tableWrap"></div>
  <aside id="panel"></aside>
</main>
<div id="tooltip"></div>
<script>
const DATA = __DATA__;

const LIGHT = ["#2a78d6","#1baf7a","#eda100","#008300","#4a3aa7","#e34948","#e87ba4","#eb6834"];
const DARK  = ["#3987e5","#199e70","#c98500","#008300","#9085e9","#e66767","#d55181","#d95926"];
const OTHER = "#898781";

const darkMq = window.matchMedia("(prefers-color-scheme: dark)");
const palette = () => darkMq.matches ? DARK : LIGHT;
const seriesColor = name => {
  const i = DATA.series.indexOf(name);
  return (name === "Other" || i < 0 || i >= 8) ? OTHER : palette()[i];
};
const surface = () => getComputedStyle(document.documentElement).getPropertyValue("--surface-1").trim();

const pts = DATA.points;
const svg = document.getElementById("plot");
const tooltip = document.getElementById("tooltip");
const panel = document.getElementById("panel");
const hidden = new Set();      // toggled-off series
let matches = null;            // Set of matching indices, or null = no search
let selected = -1;

// ---------- stats ----------
document.getElementById("stats").textContent =
  `${DATA.stats.chunks} chunks · ${DATA.stats.files} source file(s) · ` +
  `${DATA.stats.dims}-dim vectors · PCA projection (PC1 ${DATA.stats.var1}% + PC2 ${DATA.stats.var2}% of variance)`;

// ---------- legend (hidden for a single series) ----------
const legend = document.getElementById("legend");
if (DATA.series.length > 1) {
  DATA.series.forEach(name => {
    const chip = document.createElement("span");
    chip.className = "chip";
    chip.innerHTML = `<span class="dot"></span>${name}`;
    chip.querySelector(".dot").style.background = seriesColor(name);
    chip.onclick = () => {
      hidden.has(name) ? hidden.delete(name) : hidden.add(name);
      chip.classList.toggle("off", hidden.has(name));
      render(); renderTable();
    };
    legend.appendChild(chip);
  });
}

// ---------- projection / view state ----------
const M = 30; // plot margin, px
let view = null; // {x0,y0,x1,y1} in data space
function dataBounds() {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const p of pts) { x0 = Math.min(x0, p.x); x1 = Math.max(x1, p.x); y0 = Math.min(y0, p.y); y1 = Math.max(y1, p.y); }
  const px = (x1 - x0 || 1) * 0.06, py = (y1 - y0 || 1) * 0.06;
  return { x0: x0 - px, y0: y0 - py, x1: x1 + px, y1: y1 + py };
}
function sx(x) { const w = svg.clientWidth - 2 * M; return M + (x - view.x0) / (view.x1 - view.x0) * w; }
function sy(y) { const h = svg.clientHeight - 2 * M; return M + (view.y1 - y) / (view.y1 - view.y0) * h; }

function visible(i) { return !hidden.has(pts[i].series); }
function faded(i) { return matches !== null && !matches.has(i); }

// ---------- render ----------
function render() {
  if (!view) view = dataBounds();
  const ns = "http://www.w3.org/2000/svg";
  svg.textContent = "";

  // recessive gridlines at data-space quartiles
  const grid = document.createElementNS(ns, "g");
  for (let f = 0.25; f < 1; f += 0.25) {
    const gx = document.createElementNS(ns, "line");
    const X = M + f * (svg.clientWidth - 2 * M);
    gx.setAttribute("x1", X); gx.setAttribute("x2", X);
    gx.setAttribute("y1", M); gx.setAttribute("y2", svg.clientHeight - M);
    const gy = document.createElementNS(ns, "line");
    const Y = M + f * (svg.clientHeight - 2 * M);
    gy.setAttribute("y1", Y); gy.setAttribute("y2", Y);
    gy.setAttribute("x1", M); gy.setAttribute("x2", svg.clientWidth - M);
    for (const l of [gx, gy]) { l.setAttribute("stroke", getComputedStyle(document.documentElement).getPropertyValue("--grid").trim()); l.setAttribute("stroke-width", "1"); grid.appendChild(l); }
  }
  svg.appendChild(grid);

  for (let i = 0; i < pts.length; i++) {
    if (!visible(i)) continue;
    const c = document.createElementNS(ns, "circle");
    c.setAttribute("cx", sx(pts[i].x));
    c.setAttribute("cy", sy(pts[i].y));
    c.setAttribute("r", i === selected ? 7 : 5);
    c.setAttribute("fill", seriesColor(pts[i].series));
    c.setAttribute("stroke", i === selected ? getComputedStyle(document.documentElement).getPropertyValue("--ink-1").trim() : surface());
    c.setAttribute("stroke-width", "2");
    if (faded(i)) c.setAttribute("opacity", "0.18");
    svg.appendChild(c);
  }
}

// ---------- hover: nearest visible point within 14px ----------
function nearest(evt) {
  const r = svg.getBoundingClientRect();
  const mx = evt.clientX - r.left, my = evt.clientY - r.top;
  let best = -1, bd = 14 * 14;
  for (let i = 0; i < pts.length; i++) {
    if (!visible(i)) continue;
    const dx = sx(pts[i].x) - mx, dy = sy(pts[i].y) - my, d = dx * dx + dy * dy;
    if (d < bd) { bd = d; best = i; }
  }
  return best;
}
svg.addEventListener("mousemove", evt => {
  if (dragging) return;
  const i = nearest(evt);
  if (i < 0) { tooltip.style.display = "none"; return; }
  const p = pts[i];
  tooltip.innerHTML =
    `<div class="src"><span class="dot" style="background:${seriesColor(p.series)}"></span>` +
    `${esc(p.source)} · chunk ${p.chunk}</div>` +
    `<div class="snippet">${esc(p.text.slice(0, 160))}${p.text.length > 160 ? "…" : ""}</div>`;
  tooltip.style.display = "block";
  const tw = tooltip.offsetWidth, x = evt.clientX + 14 + tw > innerWidth ? evt.clientX - tw - 12 : evt.clientX + 14;
  tooltip.style.left = x + "px";
  tooltip.style.top = Math.min(evt.clientY + 12, innerHeight - tooltip.offsetHeight - 8) + "px";
});
svg.addEventListener("mouseleave", () => tooltip.style.display = "none");

// ---------- click: detail panel with nearest neighbours ----------
function cosine(a, b) { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; } // vectors are normalized
function openPanel(i) {
  selected = i;
  const p = pts[i];
  const sims = pts.map((q, j) => [cosine(p.vec, q.vec), j])
    .filter(([, j]) => j !== i).sort((a, b) => b[0] - a[0]).slice(0, 5);
  panel.innerHTML =
    `<button id="closePanel" title="Close">×</button>` +
    `<h2><span class="dot" style="background:${seriesColor(p.series)}"></span>${esc(p.source)}</h2>` +
    `<div class="meta">chunk ${p.chunk} · ${p.text.length} chars · position (${p.x}, ${p.y})</div>` +
    `<div class="text">${esc(p.text)}</div>` +
    `<h3>Nearest chunks (cosine similarity)</h3>` +
    sims.map(([s, j]) =>
      `<button class="nn" data-i="${j}"><span class="nnhead">` +
      `<span class="dot" style="background:${seriesColor(pts[j].series)}"></span>` +
      `${esc(pts[j].source)} · chunk ${pts[j].chunk}<span class="sim">${s.toFixed(3)}</span></span>` +
      `${esc(pts[j].text.slice(0, 110))}…</button>`).join("");
  panel.classList.add("open");
  panel.querySelector("#closePanel").onclick = () => { panel.classList.remove("open"); selected = -1; render(); };
  panel.querySelectorAll(".nn").forEach(b => b.onclick = () => openPanel(+b.dataset.i));
  render();
}

// ---------- zoom / pan ----------
let dragging = false, dragStart = null, moved = false;
svg.addEventListener("mousedown", evt => { dragging = true; moved = false; dragStart = { x: evt.clientX, y: evt.clientY, v: { ...view } }; });
window.addEventListener("mousemove", evt => {
  if (!dragging) return;
  const dx = evt.clientX - dragStart.x, dy = evt.clientY - dragStart.y;
  if (Math.abs(dx) + Math.abs(dy) > 3) moved = true;
  const w = svg.clientWidth - 2 * M, h = svg.clientHeight - 2 * M;
  const kx = (dragStart.v.x1 - dragStart.v.x0) / w, ky = (dragStart.v.y1 - dragStart.v.y0) / h;
  view = { x0: dragStart.v.x0 - dx * kx, x1: dragStart.v.x1 - dx * kx, y0: dragStart.v.y0 + dy * ky, y1: dragStart.v.y1 + dy * ky };
  render();
});
window.addEventListener("mouseup", evt => {
  if (dragging && !moved) { const i = nearest(evt); if (i >= 0) openPanel(i); }
  dragging = false;
});
svg.addEventListener("wheel", evt => {
  evt.preventDefault();
  const r = svg.getBoundingClientRect();
  const fx = (evt.clientX - r.left - M) / (svg.clientWidth - 2 * M);
  const fy = (evt.clientY - r.top - M) / (svg.clientHeight - 2 * M);
  const cx = view.x0 + fx * (view.x1 - view.x0), cy = view.y1 - fy * (view.y1 - view.y0);
  const k = evt.deltaY > 0 ? 1.18 : 1 / 1.18;
  view = { x0: cx - (cx - view.x0) * k, x1: cx + (view.x1 - cx) * k, y0: cy - (cy - view.y0) * k, y1: cy + (view.y1 - cy) * k };
  render();
}, { passive: false });
svg.addEventListener("dblclick", () => { view = dataBounds(); render(); });

// ---------- search ----------
document.getElementById("search").addEventListener("input", evt => {
  const q = evt.target.value.trim().toLowerCase();
  matches = q ? new Set(pts.map((p, i) => (p.text.toLowerCase().includes(q) || p.source.toLowerCase().includes(q)) ? i : -1).filter(i => i >= 0)) : null;
  document.getElementById("matchCount").textContent = matches ? `${matches.size} match(es)` : "";
  render(); renderTable();
});

// ---------- table view ----------
const tableWrap = document.getElementById("tableWrap");
const plotWrap = document.getElementById("plotWrap");
let tableMode = false;
document.getElementById("viewToggle").onclick = evt => {
  tableMode = !tableMode;
  evt.target.textContent = tableMode ? "Map view" : "Table view";
  plotWrap.style.display = tableMode ? "none" : "";
  tableWrap.style.display = tableMode ? "block" : "none";
  if (tableMode) renderTable(); else render();
};
function renderTable() {
  if (!tableMode) return;
  tableWrap.innerHTML =
    `<table><thead><tr><th>Source</th><th>Chunk</th><th>Chars</th><th>Text</th></tr></thead><tbody>` +
    pts.map((p, i) => visible(i) ?
      `<tr class="row ${faded(i) ? "dim" : ""}" data-i="${i}"><td>${esc(p.source)}</td>` +
      `<td class="num">${p.chunk}</td><td class="num">${p.text.length}</td>` +
      `<td>${esc(p.text.slice(0, 180))}${p.text.length > 180 ? "…" : ""}</td></tr>` : "").join("") +
    `</tbody></table>`;
  tableWrap.querySelectorAll("tr.row").forEach(tr => tr.onclick = () => openPanel(+tr.dataset.i));
}

function esc(s) { return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;"); }

new ResizeObserver(() => render()).observe(plotWrap);
darkMq.addEventListener("change", () => { render(); renderTable(); if (selected >= 0) openPanel(selected); });
render();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    sys.exit(main())
