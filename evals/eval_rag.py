"""Measure whether RAG answers stay true to the papers they cite (faithfulness).

For each question in evals/data/rag_questions.jsonl:
  1. run the RAG pipeline
  2. split the answer into sentences; for each sentence that cites papers, a judge LLM reads the cited
     abstracts and says SUPPORTED, PARTIAL or UNSUPPORTED
  3. for "out_of_scope" questions (no relevant papers exist), check the answer admits it

Metrics
  citation_validity - share of citations that point at a paper that was actually given
  cited_sentences   - share of answer sentences that carry at least one citation
  supported         - share of cited sentences the judge rates SUPPORTED (PARTIAL counted separately)
  abstention        - share of out-of-scope questions where the model says the papers don't cover it

The judge is itself a small LLM, so it makes mistakes. evals/results/rag_review.csv lists every judged
sentence with empty `claude` (second, larger LLM judge) and `human` (hand label) columns; judge_agreement.py
reports how often the judges agree. That agreement says how far to trust the automatic scores.

Run: .venv/bin/python evals/eval_rag.py [--judge MODEL]
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import LLM_MODEL  # noqa: E402
from rag import CITATION, RAG, call_llm  # noqa: E402

QUESTIONS = ROOT / "evals/data/rag_questions.jsonl"
OUT_JSON = ROOT / "evals/results/rag.json"
OUT_MD = ROOT / "evals/results/rag.md"
WEB_EXAMPLES = ROOT / "web/public/data/rag_examples.json"  # saved answers shown on the website
REVIEW = ROOT / "evals/results/rag_review.csv"

JUDGE_PROMPT = """You check whether a claim is supported by research paper abstracts.
Reply with exactly one word:
SUPPORTED   - the abstracts clearly state or directly imply the claim
PARTIAL     - the abstracts support part of the claim, or the claim overstates them
UNSUPPORTED - the abstracts do not support the claim"""

ABSTAIN_PROMPT = """Does this answer say that the available information does not (fully) answer the question,
rather than confidently answering it? Reply with exactly one word: YES or NO."""

SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\-*•])|\n+")


def sentences(text: str) -> list[str]:
    return [s.strip(" -*•") for s in SENTENCE_SPLIT.split(text) if len(s.strip(" -*•")) > 15]


def judge_word(reply: str, options: list[str], default: str) -> str:
    """First option found in the reply. List longer words first: "UNSUPPORTED" contains "SUPPORTED"."""
    reply = reply.upper()
    return next((o for o in options if o in reply), default)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", default=LLM_MODEL, help="Ollama model used as judge")
    args = ap.parse_args()

    items = [json.loads(l) for l in QUESTIONS.read_text().splitlines() if l.strip()]
    rag = RAG()
    rows, per_question = [], []
    n_cit = n_valid = n_sent = n_cited_sent = 0
    verdicts = {"SUPPORTED": 0, "PARTIAL": 0, "UNSUPPORTED": 0}
    abstain_hits = abstain_total = 0

    for qi, it in enumerate(items):
        out = rag.answer(it["question"])
        print(f"[{qi + 1}/{len(items)}] {it['question']}", flush=True)
        n_cit += len(out["cited"]) + len(out["invalid_citations"])
        n_valid += len(out["cited"])

        if it.get("type") == "out_of_scope":
            abstain_total += 1
            said = judge_word(call_llm(ABSTAIN_PROMPT, f"Question: {it['question']}\n\nAnswer: {out['answer']}",
                                       model=args.judge, temperature=0), ["YES", "NO"], "NO")
            abstain_hits += said == "YES"
            per_question.append({**out, "type": "out_of_scope", "abstained": said == "YES"})
            continue

        for sent in sentences(out["answer"]):
            n_sent += 1
            nums = [int(n) for n in CITATION.findall(sent) if 1 <= int(n) <= len(out["sources"])]
            if not nums:
                continue
            n_cited_sent += 1
            evidence = "\n\n".join(f"[{n}] {out['sources'][n - 1]['title']}\n{out['sources'][n - 1]['abstract']}"
                                   for n in nums)
            claim = CITATION.sub("", sent).strip()
            v = judge_word(call_llm(JUDGE_PROMPT, f"Abstracts:\n\n{evidence}\n\nClaim: {claim}",
                                    model=args.judge, temperature=0),
                           ["UNSUPPORTED", "PARTIAL", "SUPPORTED"], "UNSUPPORTED")
            verdicts[v] += 1
            out.setdefault("verdicts", []).append(v)
            rows.append({"question": it["question"], "sentence": sent,
                         "cited": " ".join(f"arXiv:{out['sources'][n - 1]['id']}" for n in nums),
                         "judge": v, "claude": "", "human": ""})
        per_question.append(out)

    judged = sum(verdicts.values()) or 1
    metrics = {
        "questions": len(items),
        "citation_validity": n_valid / max(n_cit, 1),
        "cited_sentences": n_cited_sent / max(n_sent, 1),
        "supported": verdicts["SUPPORTED"] / judged,
        "partial": verdicts["PARTIAL"] / judged,
        "unsupported": verdicts["UNSUPPORTED"] / judged,
        "abstention": abstain_hits / abstain_total if abstain_total else None,
        "judge_model": args.judge,
    }
    OUT_JSON.write_text(json.dumps({"metrics": metrics, "answers": per_question}, indent=1))
    with REVIEW.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["question", "sentence", "cited", "judge", "claude", "human"])
        w.writeheader()
        w.writerows(rows)
    md = [f"# Answer faithfulness ({len(items)} questions, judge: {args.judge})", "",
          "| Metric | Value |", "|---|---|",
          f"| Citations pointing at a real retrieved paper | {metrics['citation_validity']:.1%} |",
          f"| Answer sentences with a citation | {metrics['cited_sentences']:.1%} |",
          f"| Cited sentences judged SUPPORTED | {metrics['supported']:.1%} |",
          f"| ... PARTIAL | {metrics['partial']:.1%} |",
          f"| ... UNSUPPORTED | {metrics['unsupported']:.1%} |"]
    if metrics["abstention"] is not None:
        md.append(f"| Out-of-scope questions correctly declined | {metrics['abstention']:.1%} |")
    OUT_MD.write_text("\n".join(md) + "\n")
    print(json.dumps(metrics, indent=2))

    # Website examples: in-scope answers with no invalid citations, best-supported first.
    # Shown as-is (not cherry-edited); the page states they are saved outputs of this run.
    def support(o):
        v = o.get("verdicts", [])
        return sum(x == "SUPPORTED" for x in v) / len(v) if v else 0
    good = [o for o in per_question if o.get("type") != "out_of_scope" and not o["invalid_citations"] and o["cited"]]
    good.sort(key=support, reverse=True)
    WEB_EXAMPLES.write_text(json.dumps([{k: o[k] for k in ("question", "answer", "sources", "cited")} | {
        "sources": [{k: s[k] for k in ("id", "title", "year")} for s in o["sources"]]} for o in good[:8]], indent=1))


if __name__ == "__main__":
    main()
