"""Step 1 of the pipeline: pick the AI/ML papers out of the full arXiv dump and clean them.

Input : data/raw/arxiv-metadata-oai-snapshot.json  (one JSON object per line, ~2.9M papers)
Output: data/processed/papers.parquet               (one row per AI/ML paper)
        data/processed/filter_report.json           (how many rows each rule removed)

Run:   .venv/bin/python src/pipeline/filter_clean.py
"""

from __future__ import annotations

import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

import orjson
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/arxiv-metadata-oai-snapshot.json"
OUT = ROOT / "data/processed/papers.parquet"
REPORT = ROOT / "data/processed/filter_report.json"

# A paper counts as AI/ML if ANY of its categories is in this set.
AI_CATEGORIES = {
    "cs.AI",  # Artificial Intelligence
    "cs.LG",  # Machine Learning
    "cs.CL",  # Computation and Language (NLP)
    "cs.CV",  # Computer Vision
    "cs.NE",  # Neural and Evolutionary Computing
    "cs.MA",  # Multiagent Systems
    "stat.ML",  # Machine Learning (statistics side)
}

MIN_ABSTRACT_CHARS = 100  # shorter than this is almost always a stub, not a real abstract
WITHDRAWN = re.compile(r"\b(this (paper|article|submission) (has been|is) withdrawn|withdrawn by the author)", re.I)
WHITESPACE = re.compile(r"\s+")

SCHEMA = pa.schema([
    ("id", pa.string()),
    ("title", pa.string()),
    ("abstract", pa.string()),
    ("authors", pa.string()),
    ("categories", pa.list_(pa.string())),
    ("primary_category", pa.string()),
    ("published", pa.date32()),
    ("year", pa.int16()),
    ("doi", pa.string()),
])


def clean_text(s: str | None) -> str:
    """arXiv text has hard line breaks and double spaces from the original LaTeX; flatten them."""
    return WHITESPACE.sub(" ", s or "").strip()


def first_version_date(paper: dict):
    """The date of v1 is when the paper first appeared, which is what we want for trends."""
    versions = paper.get("versions") or []
    if not versions:
        return None
    try:
        return datetime.strptime(versions[0]["created"], "%a, %d %b %Y %H:%M:%S %Z").date()
    except (KeyError, ValueError):
        return None


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    stats = Counter()
    seen_ids: set[str] = set()
    batch: list[dict] = []
    writer = pq.ParquetWriter(OUT, SCHEMA, compression="zstd")

    def flush():
        if batch:
            writer.write_table(pa.Table.from_pylist(batch, schema=SCHEMA))
            batch.clear()

    total_bytes = RAW.stat().st_size
    with RAW.open("rb") as f, tqdm(total=total_bytes, unit="B", unit_scale=True, desc="filtering") as bar:
        for line in f:
            bar.update(len(line))
            stats["total"] += 1
            try:
                p = orjson.loads(line)
            except orjson.JSONDecodeError:
                stats["dropped_bad_json"] += 1
                continue

            cats = (p.get("categories") or "").split()
            if not AI_CATEGORIES.intersection(cats):
                stats["dropped_not_ai"] += 1
                continue

            pid = p["id"]
            if pid in seen_ids:
                stats["dropped_duplicate"] += 1
                continue

            title = clean_text(p.get("title"))
            abstract = clean_text(p.get("abstract"))
            if WITHDRAWN.search(abstract) or WITHDRAWN.search(p.get("comments") or ""):
                stats["dropped_withdrawn"] += 1
                continue
            if len(abstract) < MIN_ABSTRACT_CHARS or not title:
                stats["dropped_too_short"] += 1
                continue

            published = first_version_date(p)
            if published is None:
                stats["dropped_no_date"] += 1
                continue

            seen_ids.add(pid)
            batch.append({
                "id": pid,
                "title": title,
                "abstract": abstract,
                "authors": clean_text(p.get("authors")),
                "categories": cats,
                "primary_category": cats[0],
                "published": published,
                "year": published.year,
                "doi": p.get("doi"),
            })
            stats["kept"] += 1
            if len(batch) >= 50_000:
                flush()

    flush()
    writer.close()

    REPORT.write_text(json.dumps(dict(stats), indent=2))
    print(json.dumps(dict(stats), indent=2))


if __name__ == "__main__":
    main()
