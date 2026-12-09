"""Step 4: load papers + embeddings into LanceDB (a vector database that is just files on disk, no server).

Builds two indexes on one table:
  - a vector index (IVF-PQ, cosine): finds the nearest vectors without comparing against all 660k papers
  - a full-text index on title + abstract: classic keyword search (BM25), for exact terms like "LoRA"
Search can use either, or both combined ("hybrid"); see src/search.py.

Run:   .venv/bin/python src/pipeline/build_index.py
       .venv/bin/python src/pipeline/build_index.py --test 40000   # small test table
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import lancedb
import numpy as np
import pandas as pd
import pyarrow as pa

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import LANCEDB_DIR, PAPERS, TOPICS, load_embeddings  # noqa: E402

warnings.filterwarnings("ignore", category=DeprecationWarning)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", type=int, default=None)
    args = ap.parse_args()
    table_name = "papers_test" if args.test else "papers"

    t0 = time.time()
    emb = load_embeddings(args.test)
    n = len(emb)
    df = pd.read_parquet(PAPERS, columns=["id", "title", "abstract", "authors", "primary_category", "year"]).iloc[:n]
    topics_path = TOPICS.with_name(TOPICS.stem + "_test.parquet") if args.test else TOPICS
    if topics_path.exists():
        df = df.merge(pd.read_parquet(topics_path, columns=["id", "topic"]), on="id", how="left")
    else:
        df["topic"] = -1
    df["topic"] = df["topic"].fillna(-1).astype("int16")
    df["year"] = df["year"].astype("int16")
    df["text"] = df["title"] + ". " + df["abstract"]  # one column for keyword search (one index per column)

    table = pa.Table.from_pandas(df.reset_index(drop=True), preserve_index=False)
    vectors = pa.FixedSizeListArray.from_arrays(pa.array(emb.reshape(-1), type=pa.float32()), emb.shape[1])
    table = table.append_column("vector", vectors)

    db = lancedb.connect(LANCEDB_DIR)
    tbl = db.create_table(table_name, table, mode="overwrite")
    print(f"wrote {n:,} rows in {time.time() - t0:.0f}s")

    # IVF-PQ: split the space into ~sqrt(n) cells, and compress each vector to 48 bytes.
    # A search only scans the closest cells, then re-checks the best candidates with exact vectors.
    partitions = max(16, int(np.sqrt(n)))
    tbl.create_index(metric="cosine", vector_column_name="vector", index_type="IVF_PQ",
                     num_partitions=partitions, num_sub_vectors=48)
    print(f"vector index built ({partitions} partitions) at {time.time() - t0:.0f}s")

    # stemming makes "training" match "trained"; stop words ("the", "of") are ignored
    tbl.create_fts_index("text", stem=True, remove_stop_words=True, replace=True)
    print(f"full-text index built at {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
