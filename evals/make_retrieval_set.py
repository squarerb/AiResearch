"""Build a search test set: for sampled papers, the local LLM writes the question a researcher would type to
find that paper. A search is then correct if it returns that paper ("known-item" retrieval).

The question must paraphrase, not copy the title, otherwise keyword search would win trivially.
Papers are sampled evenly across topics (2 per topic), from 2015 on, so every part of the map is tested.

Output: evals/data/retrieval_synthetic.jsonl  ({"id", "title", "topic", "question"} per line)
Run:    .venv/bin/python evals/make_retrieval_set.py [--per-topic 2]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import PAPERS, TOPICS  # noqa: E402
from rag import call_llm  # noqa: E402

OUT = ROOT / "evals/data/retrieval_synthetic.jsonl"

PROMPT = """You write realistic search queries for testing a research paper search engine.
Given a paper, write ONE question a researcher would type when looking for exactly this kind of work.
Rules: 8 to 20 words; describe the problem and idea in your own words; do NOT reuse distinctive words or the
method name from the title; no quotes. Reply with only the question."""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-topic", type=int, default=2)
    args = ap.parse_args()

    df = pd.read_parquet(PAPERS, columns=["id", "title", "abstract", "year"]).merge(
        pd.read_parquet(TOPICS, columns=["id", "topic"]), on="id")
    df = df[df.year >= 2015]
    sample = df.groupby("topic").sample(n=args.per_topic, random_state=0)  # every topic has far more than 2 papers

    done = {json.loads(l)["id"] for l in OUT.read_text().splitlines()} if OUT.exists() else set()
    with OUT.open("a") as f:
        for _, p in sample.iterrows():
            if p.id in done:
                continue
            q = call_llm(PROMPT, f"Title: {p.title}\n\nAbstract: {p.abstract}", temperature=0.3)
            q = q.strip().strip('"').splitlines()[0]
            f.write(json.dumps({"id": p.id, "title": p.title, "topic": int(p.topic), "question": q}) + "\n")
            f.flush()
            print(f"{p.id}: {q}", flush=True)


if __name__ == "__main__":
    main()
