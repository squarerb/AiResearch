"""Step 3: group papers into research topics, name them from their words, and place every paper on a 2-D map.

How it works
  1. Topics   - k-means on the embeddings. Papers with similar meaning have nearby vectors, so each
                cluster is a set of papers about the same thing. K topics (default 150).
  2. Areas    - the topic centres are clustered again (agglomerative) into ~20 broad research areas,
                so the map can be read zoomed out (areas) and zoomed in (topics).
  3. Keywords - c-TF-IDF: words that are frequent inside one topic but rare across the other topics
                describe that topic best (the method BERTopic uses).
  4. Map      - UMAP squeezes the 384-D vectors down to 2-D x/y positions, keeping close papers close.
                It is fitted on a sample and then used to place every paper (much cheaper than fitting all).
  5. Trends   - papers per topic per year, and each topic's share of that year's papers.

Input : papers.parquet, embeddings.npy
Output: paper_topics.parquet  (id, topic, area, x, y)
        topic_info.json       (per topic: size, keywords, closest papers, area, yearly counts/shares, growth)

Run:   .venv/bin/python src/pipeline/topics.py              # full run
       .venv/bin/python src/pipeline/topics.py --test 40000 # quick check on the first 40k papers
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import AgglomerativeClustering, MiniBatchKMeans
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import PAPERS, TOPIC_INFO, TOPICS, load_embeddings  # noqa: E402

# Words that appear in nearly every abstract and say nothing about the topic.
RESEARCH_STOP_WORDS = {
    "paper", "propose", "proposed", "proposes", "method", "methods", "approach", "approaches", "results",
    "result", "show", "shows", "shown", "based", "using", "use", "used", "new", "novel", "work", "present",
    "presents", "study", "studies", "problem", "problems", "performance", "state", "art", "existing",
    "demonstrate", "experiments", "experimental", "achieve", "achieves", "outperforms", "significantly",
    "framework", "task", "tasks", "data", "model", "models", "learning", "different", "large", "high",
    "provide", "provides", "introduce", "address", "improve", "improves", "improved", "effective",
    "effectiveness", "extensive", "benchmark", "benchmarks", "code", "available", "github", "com", "https",
    "http", "furthermore", "moreover", "additionally", "specifically", "particular", "various", "recent",
    "recently", "including", "existing", "challenge", "challenges", "challenging", "key", "ii", "et", "al",
}
STOP_WORDS = list(ENGLISH_STOP_WORDS | RESEARCH_STOP_WORDS)

TREND_RECENT = (2025, 2026)  # compare these years' share ...
TREND_BASE = (2022, 2023)    # ... against these years' share


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def cluster_topics(emb: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    km = MiniBatchKMeans(n_clusters=k, batch_size=8192, n_init=3, max_iter=200, random_state=0)
    labels = km.fit_predict(emb)
    centres = km.cluster_centers_ / np.linalg.norm(km.cluster_centers_, axis=1, keepdims=True)
    return labels, centres


def group_areas(centres: np.ndarray, n_areas: int) -> np.ndarray:
    return AgglomerativeClustering(n_clusters=n_areas, linkage="ward").fit_predict(centres)


def ctfidf_keywords(texts: pd.Series, labels: np.ndarray, k: int, top_n: int = 10) -> list[list[str]]:
    vec = CountVectorizer(stop_words=STOP_WORDS, ngram_range=(1, 2), min_df=10, max_features=60_000,
                          token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9\-]+\b")
    # Learn the vocabulary from a sample: collecting every word pair of 660k abstracts first would need
    # many GB of RAM. Counting with a fixed vocabulary afterwards is cheap.
    sample = texts.sample(min(len(texts), 150_000), random_state=0)
    vec.fit(sample)
    doc_term = vec.transform(texts)                                       # papers x words
    one_hot = sparse.csr_matrix((np.ones(len(labels)), (labels, np.arange(len(labels)))), shape=(k, len(labels)))
    topic_term = (one_hot @ doc_term).astype(np.float64)                  # topics x words (word counts per topic)
    tf = sparse.diags(1 / np.maximum(topic_term.sum(axis=1).A1, 1)) @ topic_term
    avg_words = topic_term.sum() / k
    idf = np.log(1 + avg_words / np.maximum(topic_term.sum(axis=0).A1, 1))
    scores = (tf @ sparse.diags(idf)).toarray()
    vocab = vec.get_feature_names_out()
    keywords = []
    for row in scores:
        top = [vocab[i] for i in row.argsort()[::-1][: top_n * 2]]
        # drop a single word if a top phrase already contains it ("neural" next to "neural radiance")
        kept = [w for w in top if not any(w != o and w in o.split() for o in top)]
        keywords.append(kept[:top_n])
    return keywords


def map_2d(emb: np.ndarray, fit_sample: int) -> np.ndarray:
    import umap  # imported here: slow to import, only needed for this step

    rng = np.random.default_rng(0)
    idx = rng.choice(len(emb), size=min(fit_sample, len(emb)), replace=False)
    reducer = umap.UMAP(n_neighbors=30, min_dist=0.05, metric="cosine", random_state=0, low_memory=True)
    reducer.fit(emb[idx])
    log(f"  UMAP fitted on {len(idx):,} papers; placing all {len(emb):,}")
    xy = np.empty((len(emb), 2), dtype=np.float32)
    step = 50_000
    for lo in range(0, len(emb), step):
        xy[lo: lo + step] = reducer.transform(emb[lo: lo + step])
        log(f"  placed {min(lo + step, len(emb)):,}/{len(emb):,}")
    return xy


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", type=int, default=None, help="only use the first N papers (for a quick check)")
    ap.add_argument("--topics", type=int, default=150)
    ap.add_argument("--areas", type=int, default=20)
    ap.add_argument("--umap-sample", type=int, default=120_000)
    args = ap.parse_args()

    emb = load_embeddings(args.test)
    n = len(emb)
    papers = pd.read_parquet(PAPERS, columns=["id", "title", "abstract", "year"]).iloc[:n].reset_index(drop=True)
    k = min(args.topics, max(10, n // 300))
    n_areas = min(args.areas, k // 3)
    out_topics = TOPICS.with_name(TOPICS.stem + "_test.parquet") if args.test else TOPICS
    out_info = TOPIC_INFO.with_name(TOPIC_INFO.stem + "_test.json") if args.test else TOPIC_INFO
    log(f"{n:,} papers -> {k} topics in {n_areas} areas")

    labels, centres = cluster_topics(emb, k)
    log("topics clustered")
    areas = group_areas(centres, n_areas)

    keywords = ctfidf_keywords(papers["title"] + ". " + papers["abstract"], labels, k)
    log("keywords extracted")

    xy = map_2d(emb, args.umap_sample)
    log("2-D map done")

    papers["topic"] = labels.astype(np.int16)
    papers["area"] = areas[labels].astype(np.int16)
    papers["x"], papers["y"] = xy[:, 0], xy[:, 1]
    papers[["id", "topic", "area", "x", "y"]].to_parquet(out_topics, index=False)

    # Trends: how many papers each topic got per year, and what share of that year's papers that is.
    counts = papers.groupby(["topic", "year"]).size().unstack(fill_value=0)
    shares = counts / counts.sum(axis=0)

    def mean_share(t: int, years: tuple[int, int]) -> float:
        cols = [y for y in years if y in shares.columns]
        return float(shares.loc[t, cols].mean()) if cols else 0.0

    sims = emb @ centres.T  # cosine similarity of every paper to every topic centre
    info = []
    for t in range(k):
        members = np.flatnonzero(labels == t)
        closest = members[np.argsort(-sims[members, t])[:8]]
        base, recent = mean_share(t, TREND_BASE), mean_share(t, TREND_RECENT)
        info.append({
            "topic": t,
            "area": int(areas[t]),
            "size": int(len(members)),
            "keywords": keywords[t],
            "label": None,  # filled in later by label_topics.py (local LLM)
            "example_papers": [{"id": papers.id[i], "title": papers.title[i], "year": int(papers.year[i])} for i in closest],
            "centre_xy": [float(np.median(xy[members, 0])), float(np.median(xy[members, 1]))],
            "counts_by_year": {int(y): int(c) for y, c in counts.loc[t].items() if c},
            "share_by_year": {int(y): round(float(s), 6) for y, s in shares.loc[t].items() if s},
            # >1 means the topic takes a bigger slice of AI research now than in TREND_BASE years
            "growth": round((recent + 1e-6) / (base + 1e-6), 3),
        })
    out_info.write_text(json.dumps({"n_papers": n, "n_topics": k, "n_areas": n_areas, "topics": info}, indent=1))
    log(f"saved {out_topics.name} and {out_info.name}")


if __name__ == "__main__":
    main()
