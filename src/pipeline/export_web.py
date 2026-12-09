"""Step 5: pack the results into small static files the website loads (no server needed, so it can live on
GitHub Pages for free).

web/public/data/
  topics.json     topic + area names, keywords, yearly shares, growth, map position
  coords.bin      x, y map position of every paper (float32 pairs)
  topic_ids.bin   topic of every paper (uint16)
  map_sample.bin  which papers are drawn as dots (uint32 indices; drawing all 660k would be slow)
  map_titles.json titles/ids/years of the drawn papers (for hover and click)
  search.bin      every paper's embedding squeezed to 1 bit per number (384 bits = 48 bytes per paper).
                  The browser embeds the query with the same model and ranks papers by
                  sum(query[j] * (bit_j ? +1 : -1)). 32x smaller than float32 vectors, at a small cost
                  in accuracy that evals/eval_retrieval.py can measure (--binary).
  search_meta.json ids, titles, years of every paper (same order as search.bin)

Run: .venv/bin/python src/pipeline/export_web.py [--test] [--map-points 150000]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import PAPERS, ROOT, TOPIC_INFO, TOPICS, load_embeddings  # noqa: E402

OUT = ROOT / "web/public/data"
FIRST_YEAR = 2010  # earlier years have too few papers for meaningful shares


def to_bits(emb: np.ndarray) -> np.ndarray:
    return np.packbits(emb > 0, axis=1)  # (n, 48) uint8


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--map-points", type=int, default=150_000)
    args = ap.parse_args()
    sfx = "_test" if args.test else ""
    OUT.mkdir(parents=True, exist_ok=True)

    info = json.loads(TOPIC_INFO.with_name(TOPIC_INFO.stem + sfx + ".json").read_text())
    pt = pd.read_parquet(TOPICS.with_name(TOPICS.stem + sfx + ".parquet"))
    n = len(pt)
    papers = pd.read_parquet(PAPERS, columns=["id", "title", "year"]).iloc[:n].reset_index(drop=True)
    assert (papers.id.values == pt.id.values).all(), "papers and topics are out of order"

    # ---- topics.json
    years = list(range(FIRST_YEAR, int(papers.year.max()) + 1))
    year_totals = papers.year.value_counts().reindex(years, fill_value=0)
    area_names = {a["area"]: a["label"] for a in info.get("areas", [])}
    topics = []
    for t in info["topics"]:
        topics.append({
            "id": t["topic"],
            "area": t["area"],
            "label": t.get("label") or ", ".join(t["keywords"][:3]),
            "keywords": t["keywords"][:8],
            "size": t["size"],
            "growth": t["growth"],
            "share": [round(t["share_by_year"].get(str(y), 0.0), 5) for y in years],
            "count": [t["counts_by_year"].get(str(y), 0) for y in years],
            "xy": [round(v, 3) for v in t["centre_xy"]],
            "examples": t["example_papers"][:4],
        })
    areas = []
    for a in sorted({t["area"] for t in info["topics"]}):
        members = pt[pt.area == a]
        # label sits on the area's largest topic: an area's median point can fall between its parts
        biggest = max((t for t in info["topics"] if t["area"] == a), key=lambda t: t["size"])
        areas.append({"id": int(a), "label": area_names.get(a, f"Area {a}"),
                      "xy": [round(v, 3) for v in biggest["centre_xy"]], "size": int(len(members))})
    (OUT / "topics.json").write_text(json.dumps({
        "n_papers": n, "years": years, "year_totals": year_totals.tolist(), "topics": topics, "areas": areas,
        # frame the middle 99% of papers, so a few far-off outliers don't shrink the whole map
        "bounds": [float(pt.x.quantile(0.005)), float(pt.y.quantile(0.005)),
                   float(pt.x.quantile(0.995)), float(pt.y.quantile(0.995))],
    }, separators=(",", ":")))

    # ---- positions and topics of every paper (search results can land anywhere on the map)
    (OUT / "coords.bin").write_bytes(pt[["x", "y"]].to_numpy(np.float32).tobytes())
    (OUT / "topic_ids.bin").write_bytes(pt.topic.to_numpy(np.uint16).tobytes())

    # ---- the dots drawn on the map: a random sample, plus their titles for hover
    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(n, size=min(args.map_points, n), replace=False)).astype(np.uint32)
    (OUT / "map_sample.bin").write_bytes(idx.tobytes())
    (OUT / "map_titles.json").write_text(json.dumps({
        "id": papers.id.values[idx].tolist(), "title": papers.title.values[idx].tolist(),
        "year": papers.year.values[idx].astype(int).tolist()}, separators=(",", ":")))

    # ---- search corpus (all papers)
    (OUT / "search.bin").write_bytes(to_bits(load_embeddings(n if args.test else None)).tobytes())
    (OUT / "search_meta.json").write_text(json.dumps({
        "id": papers.id.tolist(), "title": papers.title.tolist(), "year": papers.year.astype(int).tolist()},
        separators=(",", ":")))

    for p in sorted(OUT.iterdir()):
        print(f"{p.name:18s} {p.stat().st_size / 1e6:7.1f} MB")


if __name__ == "__main__":
    main()
