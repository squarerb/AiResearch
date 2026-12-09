"""How far can we trust the LLM judge (qwen3:4b-instruct, the same model that wrote the answers)?

evals/results/rag_review.csv has three label columns per judged sentence:
  judge  - the automatic judge (eval_rag.py)
  claude - an independent second judge: a larger, different LLM (Claude) that read every sentence against
           the cited abstracts. Not a human label.
  human  - hand labels from a person (a spot-check sample)
Each is SUPPORTED, PARTIAL or UNSUPPORTED.

Run: .venv/bin/python evals/judge_agreement.py [rag_review_baseline.csv]
"""

import csv
from collections import Counter
from pathlib import Path

import sys
REVIEW = Path(__file__).resolve().parent / "results" / (sys.argv[1] if len(sys.argv) > 1 else "rag_review.csv")
LABELS = ["SUPPORTED", "PARTIAL", "UNSUPPORTED"]
rows = list(csv.DictReader(REVIEW.open()))


def norm(v):
    return v.strip().upper()


def compare(a, b, subset):
    pairs = [(norm(r[a]), norm(r[b])) for r in subset if norm(r[a]) and norm(r[b])]
    if not pairs:
        return None
    agree = sum(x == y for x, y in pairs)
    print(f"{a} vs {b}: {agree}/{len(pairs)} agree ({agree / len(pairs):.0%})")
    off = Counter(f"{x} -> {y}" for x, y in pairs if x != y)
    if off:
        print(f"   disagreements ({a} -> {b}):", dict(off))
    return agree / len(pairs)


for col in ["judge", "claude", "human"]:
    c = Counter(norm(r[col]) for r in rows if norm(r[col]))
    n = sum(c.values())
    if n:
        print(f"{col:6s} ({n} rows): " + ", ".join(f"{l} {c[l] / n:.1%}" for l in LABELS))
print()
compare("judge", "claude", rows)
human_rows = [r for r in rows if norm(r["human"])]
if human_rows:
    compare("human", "claude", human_rows)
    compare("human", "judge", human_rows)
else:
    print("No human spot-check labels yet.")
