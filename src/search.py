"""Semantic search over the papers.

Three modes:
  vector  - embed the query with the same model as the papers, return the closest papers (meaning-based)
  keyword - BM25 full-text search on title + abstract (exact-word based)
  hybrid  - run both and merge the two rankings with Reciprocal Rank Fusion (RRF):
            each paper scores sum(1 / (60 + rank)) over the lists it appears in.
            Meaning-based search misses rare exact terms; keyword search misses paraphrases; hybrid gets both.
  rerank  - hybrid, then a cross-encoder (BAAI/bge-reranker-base) reads the question together with each of
            the top 20 papers and scores how well they match. Its ranking is blended with the hybrid ranking
            by RRF again: on its own the reranker scored WORSE (it was trained on general web text and is
            fooled by shared words, e.g. "retrieval models" vs "phase retrieval"), blended it scored best.
            See evals/results/retrieval.md.

Use from Python:   from search import Searcher; Searcher().search("efficient fine-tuning of LLMs")
Use from terminal: .venv/bin/python src/search.py "efficient fine-tuning of LLMs" --mode hybrid
"""

from __future__ import annotations

import argparse
from functools import cached_property

import lancedb

from common import EMBED_MODEL, LANCEDB_DIR, QUERY_PREFIX

COLUMNS = ["id", "title", "abstract", "authors", "year", "primary_category", "topic"]
RRF_K = 60
RERANK_MODEL = "BAAI/bge-reranker-base"
RERANK_TOP = 20


class Searcher:
    def __init__(self, table: str = "papers"):
        self.tbl = lancedb.connect(LANCEDB_DIR).open_table(table)

    @cached_property
    def encoder(self):
        from sentence_transformers import SentenceTransformer
        # CPU is plenty for one short query at a time, and leaves the GPU free for the LLM.
        return SentenceTransformer(EMBED_MODEL, device="cpu")

    @cached_property
    def reranker(self):
        import torch
        from sentence_transformers import CrossEncoder
        # max_length 320 tokens fits a title + abstract; longer settings froze the Mac GPU in testing.
        dev = "mps" if torch.backends.mps.is_available() else "cpu"
        ce = CrossEncoder(RERANK_MODEL, device=dev, max_length=320)
        if dev == "mps":
            ce.model.half()  # about 3x faster, same ranking
        return ce

    def embed_query(self, query: str):
        return self.encoder.encode(QUERY_PREFIX + query, normalize_embeddings=True)

    def _where(self, year_from: int | None, year_to: int | None) -> str | None:
        parts = []
        if year_from:
            parts.append(f"year >= {int(year_from)}")
        if year_to:
            parts.append(f"year <= {int(year_to)}")
        return " AND ".join(parts) or None

    def vector(self, query: str, k: int = 10, year_from=None, year_to=None, nprobes: int = 40) -> list[dict]:
        q = self.tbl.search(self.embed_query(query)).metric("cosine").nprobes(nprobes).refine_factor(10)
        where = self._where(year_from, year_to)
        if where:
            q = q.where(where, prefilter=True)
        rows = q.select(COLUMNS).limit(k).to_list()
        for r in rows:
            r["score"] = 1 - r.pop("_distance")  # cosine similarity
        return rows

    def keyword(self, query: str, k: int = 10, year_from=None, year_to=None) -> list[dict]:
        q = self.tbl.search(query, query_type="fts", fts_columns="text")
        where = self._where(year_from, year_to)
        if where:
            q = q.where(where, prefilter=True)
        rows = q.select(COLUMNS).limit(k).to_list()
        for r in rows:
            r["score"] = r.pop("_score", 0.0)
        return rows

    def hybrid(self, query: str, k: int = 10, year_from=None, year_to=None) -> list[dict]:
        pool = max(k * 5, 50)
        lists = [self.vector(query, pool, year_from, year_to), self.keyword(query, pool, year_from, year_to)]
        fused: dict[str, dict] = {}
        for rows in lists:
            for rank, r in enumerate(rows):
                entry = fused.setdefault(r["id"], {**r, "score": 0.0})
                entry["score"] += 1 / (RRF_K + rank + 1)
        return sorted(fused.values(), key=lambda r: -r["score"])[:k]

    def rerank(self, query: str, k: int = 10, year_from=None, year_to=None) -> list[dict]:
        pool = self.hybrid(query, max(k, 50), year_from, year_to)
        top = pool[:RERANK_TOP]
        if not top:
            return []
        scores = self.reranker.predict([(query, p["title"] + ". " + p["abstract"]) for p in top], batch_size=25)
        order = sorted(range(len(top)), key=lambda i: -scores[i])
        rerank_pos = {i: pos for pos, i in enumerate(order)}
        for i, p in enumerate(top):
            p["rerank_score"] = float(scores[i])
            p["score"] = 1 / (RRF_K + i + 1) + 1 / (RRF_K + rerank_pos[i] + 1)
        return (sorted(top, key=lambda r: -r["score"]) + pool[RERANK_TOP:])[:k]

    def search(self, query: str, k: int = 10, mode: str = "rerank", year_from=None, year_to=None) -> list[dict]:
        return getattr(self, mode)(query, k, year_from, year_to)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("-k", type=int, default=10)
    ap.add_argument("--mode", choices=["vector", "keyword", "hybrid", "rerank"], default="rerank")
    ap.add_argument("--from", dest="year_from", type=int)
    ap.add_argument("--to", dest="year_to", type=int)
    ap.add_argument("--table", default="papers")
    a = ap.parse_args()
    for r in Searcher(a.table).search(a.query, a.k, a.mode, a.year_from, a.year_to):
        print(f"{r['score']:.3f}  [{r['year']}] {r['title']}  (arXiv:{r['id']})")


if __name__ == "__main__":
    main()
