"""Paths and small helpers shared by every step of the project."""

from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"

PAPERS = DATA / "papers.parquet"          # step 1: cleaned AI/ML papers
EMBEDDINGS = DATA / "embeddings.npy"      # step 2: one 384-number vector per paper
EMB_CHUNKS = DATA / "emb_chunks"          # step 2 checkpoints
TOPICS = DATA / "paper_topics.parquet"    # step 3: topic + map position per paper
TOPIC_INFO = DATA / "topic_info.json"     # step 3: keywords, size, yearly counts per topic
LANCEDB_DIR = DATA / "lancedb"            # step 4: vector database

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
# bge models are trained to put this in front of a search *query* (not in front of documents).
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

LLM_MODEL = "qwen3:4b-instruct"           # runs locally through Ollama
OLLAMA_URL = "http://localhost:11434"


def load_embeddings(limit: int | None = None) -> np.ndarray:
    """All embeddings as float32. While step 2 is still running, `limit` lets us test on the chunks done so far."""
    if EMBEDDINGS.exists() and limit is None:
        return np.load(EMBEDDINGS).astype(np.float32)
    chunks = sorted(EMB_CHUNKS.glob("chunk_*.npy"))
    emb = np.concatenate([np.load(p) for p in chunks]).astype(np.float32)
    return emb[:limit] if limit else emb
