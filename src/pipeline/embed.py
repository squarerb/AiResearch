"""Step 2 of the pipeline: turn every paper into an embedding (a list of 384 numbers that captures its meaning).

Model: BAAI/bge-small-en-v1.5
  - free, runs locally on the Mac's GPU (Apple "MPS")
  - small (33M parameters) but strong at retrieval for its size
  - also available for the browser (transformers.js), so the website can embed a visitor's
    search query with the exact same model and compare it to these vectors

What gets embedded: "title. abstract" for each paper.
Vectors are normalised to length 1, so cosine similarity is just a dot product.

Input : data/processed/papers.parquet
Output: data/processed/embeddings.npy      float16 matrix, row i = paper i of papers.parquet
        data/processed/emb_chunks/          per-chunk checkpoints, so a stopped run resumes

Run:   .venv/bin/python src/pipeline/embed.py
"""

from __future__ import annotations

import os

# Cap how much of the shared (CPU + GPU) memory PyTorch may take on Apple Silicon.
# Must be set before torch is imported.
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.35")  # hard limit
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.25")   # start freeing cache here; must be below the limit

import gc
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[2]
PAPERS = ROOT / "data/processed/papers.parquet"
CHUNK_DIR = ROOT / "data/processed/emb_chunks"
OUT = ROOT / "data/processed/embeddings.npy"

MODEL_NAME = "BAAI/bge-small-en-v1.5"
MAX_TOKENS = 512   # the model's limit; almost every title + abstract fits
CHUNK = 5_000      # papers per checkpoint file
BATCH = 32         # small batches keep GPU memory low; on a 16 GB Mac, 128 pushed the system into swap


def main() -> None:
    CHUNK_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(PAPERS, columns=["title", "abstract"])
    texts = (df["title"] + ". " + df["abstract"]).tolist()
    del df  # free the DataFrame copy; the list of strings is all we need
    n = len(texts)

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = SentenceTransformer(MODEL_NAME, device=device)
    model.max_seq_length = MAX_TOKENS
    if device == "mps":
        # 16-bit maths: ~2x faster on the Mac GPU; vectors match 32-bit ones to cosine > 0.999
        model.half()
    print(f"{n:,} papers, model={MODEL_NAME}, device={device}")

    start = time.time()
    done = 0
    for i, lo in enumerate(range(0, n, CHUNK)):
        path = CHUNK_DIR / f"chunk_{i:04d}.npy"
        hi = min(lo + CHUNK, n)
        if path.exists():  # already finished in an earlier run
            continue
        vecs = model.encode(
            texts[lo:hi],
            batch_size=BATCH,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        np.save(path, vecs.astype(np.float16))
        # PyTorch keeps freed GPU memory cached for reuse; hand it back to macOS after each chunk.
        del vecs
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()
        done += hi - lo
        rate = done / (time.time() - start)
        print(f"{hi:,}/{n:,} papers  ({rate:,.0f}/s, ~{(n - hi) / rate / 60:.0f} min left)", flush=True)

    chunks = sorted(CHUNK_DIR.glob("chunk_*.npy"))
    emb = np.concatenate([np.load(p) for p in chunks])
    assert emb.shape[0] == n, f"expected {n} rows, got {emb.shape[0]}"
    np.save(OUT, emb)
    print(f"saved {emb.shape} to {OUT}")


if __name__ == "__main__":
    main()
