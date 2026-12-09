"""Step 3b: give every topic (and every broad area) a short human-readable name with the local LLM.

The LLM sees each topic's c-TF-IDF keywords and its most central paper titles, and returns a 2-6 word name.
Areas are then named from the names of the topics inside them.

Run after topics.py:  .venv/bin/python src/pipeline/label_topics.py   (add --test to use the test output)
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import TOPIC_INFO  # noqa: E402
from rag import call_llm  # noqa: E402

TOPIC_PROMPT = """You name clusters of AI/ML research papers for a map of the field.
Reply with ONLY the name: 2 to 6 words, specific, in Title Case, no quotes, no trailing period.
Prefer the established research term (e.g. "Neural Radiance Fields", "LLM Jailbreak Attacks", "Graph Neural Networks")."""

AREA_PROMPT = """You name broad areas of AI/ML research, each made of several narrower topics.
Reply with ONLY the name: 1 to 4 words, in Title Case, no quotes, no trailing period."""


def clean(name: str) -> str:
    return name.strip().splitlines()[0].strip(" \"'*.#").removeprefix("Name:").strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    args = ap.parse_args()
    path = TOPIC_INFO.with_name(TOPIC_INFO.stem + "_test.json") if args.test else TOPIC_INFO
    info = json.loads(path.read_text())

    for t in info["topics"]:
        if t.get("label"):
            continue  # already named (lets an interrupted run resume)
        titles = "\n".join(f"- {p['title']}" for p in t["example_papers"])
        user = f"Keywords: {', '.join(t['keywords'])}\n\nTypical paper titles:\n{titles}\n\nName:"
        t["label"] = clean(call_llm(TOPIC_PROMPT, user, temperature=0.0))
        print(f"{t['topic']:4d}  {t['label']}", flush=True)
        path.write_text(json.dumps(info, indent=1))

    by_area = defaultdict(list)
    for t in info["topics"]:
        by_area[t["area"]].append(t)
    info["areas"] = []
    for area, topics in sorted(by_area.items()):
        names = "\n".join(f"- {t['label']}" for t in sorted(topics, key=lambda t: -t["size"]))
        label = clean(call_llm(AREA_PROMPT, f"Topics in this area:\n{names}\n\nArea name:", temperature=0.0))
        info["areas"].append({"area": area, "label": label, "topics": [t["topic"] for t in topics],
                              "size": sum(t["size"] for t in topics)})
        print(f"area {area:2d}  {label}", flush=True)
    path.write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
