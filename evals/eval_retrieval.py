"""Measure search quality on the test set from make_retrieval_set.py.

For each question we know which paper it was written from. We report, per search mode:
  Hit@1 / Hit@5 / Hit@10 - share of questions whose paper appears in the top 1 / 5 / 10 results
  MRR                     - mean of 1/rank of the paper (1.0 = always first; 0 if not in top 10)
  p50 latency             - median time per search

And for the vector index itself:
  ANN recall@10 - overlap between the IVF-PQ index's top 10 and an exact brute-force top 10.
                  This shows how much accuracy the speed-up of the index costs.

Output: evals/results/retrieval.json and evals/results/retrieval.md
Run:    .venv/bin/python evals/eval_retrieval.py
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import PAPERS, load_embeddings  # noqa: E402
from search import Searcher  # noqa: E402

SET = ROOT / "evals/data/retrieval_synthetic.jsonl"
OUT_JSON = ROOT / "evals/results/retrieval.json"
OUT_MD = ROOT / "evals/results/retrieval.md"
K = 10


def main() -> None:
    items = [json.loads(l) for l in SET.read_text().splitlines()]
    s = Searcher()
    results = {}

    for mode in ["vector", "keyword", "hybrid", "rerank"]:
        ranks, times = [], []
        for it in items:
            t = time.perf_counter()
            ids = [r["id"] for r in s.search(it["question"], K, mode)]
            times.append(time.perf_counter() - t)
            ranks.append(ids.index(it["id"]) + 1 if it["id"] in ids else None)
        results[mode] = {
            "hit@1": np.mean([r == 1 for r in ranks]),
            "hit@5": np.mean([r is not None and r <= 5 for r in ranks]),
            "hit@10": np.mean([r is not None for r in ranks]),
            "mrr": np.mean([1 / r if r else 0 for r in ranks]),
            "p50_ms": statistics.median(times) * 1000,
        }
        print(mode, {k: round(v, 3) for k, v in results[mode].items()}, flush=True)

    # ANN recall: approximate index vs exact search over all vectors.
    # Also the website's in-browser search: 1 bit per dimension (sign), scored as bits @ query.
    emb = load_embeddings()
    signs = np.where(emb > 0, 1, -1).astype(np.int8)
    ids_all = pd.read_parquet(PAPERS, columns=["id"])["id"].to_numpy()
    overlaps, browser_ranks = [], []
    for it in items:
        q = s.embed_query(it["question"])
        exact = set(ids_all[np.argpartition(-(emb @ q), K)[:K]])
        approx = {r["id"] for r in s.vector(it["question"], K)}
        overlaps.append(len(exact & approx) / K)
        top = ids_all[np.argsort(-(signs @ q))[:K]].tolist()
        browser_ranks.append(top.index(it["id"]) + 1 if it["id"] in top else None)
    results["ann_recall@10"] = float(np.mean(overlaps))
    results["browser_1bit"] = {
        "hit@1": np.mean([r == 1 for r in browser_ranks]),
        "hit@5": np.mean([r is not None and r <= 5 for r in browser_ranks]),
        "hit@10": np.mean([r is not None for r in browser_ranks]),
        "mrr": np.mean([1 / r if r else 0 for r in browser_ranks]),
        "p50_ms": float("nan"),
    }
    print("ANN recall@10", round(results["ann_recall@10"], 3), "| browser 1-bit", results["browser_1bit"])

    results["n_questions"] = len(items)
    OUT_JSON.write_text(json.dumps(results, indent=2, default=float))
    lines = [f"# Search evaluation ({len(items)} questions, known-item)", "",
             "| Mode | Hit@1 | Hit@5 | Hit@10 | MRR | p50 latency |", "|---|---|---|---|---|---|"]
    for mode in ["vector", "keyword", "hybrid", "rerank", "browser_1bit"]:
        r = results[mode]
        ms = "in browser" if mode == "browser_1bit" else f"{r['p50_ms']:.0f} ms"
        lines.append(f"| {mode} | {r['hit@1']:.1%} | {r['hit@5']:.1%} | {r['hit@10']:.1%} | {r['mrr']:.3f} | {ms} |")
    lines += ["", f"Vector index (IVF-PQ) recall@10 vs exact search: **{results['ann_recall@10']:.1%}**"]
    OUT_MD.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
