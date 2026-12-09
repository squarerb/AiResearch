"""Answer questions about AI research from real papers, with citations (RAG = retrieval-augmented generation).

  1. Retrieve - hybrid search + reranker finds the papers most relevant to the question.
  2. Generate - a local LLM (qwen3:4b-instruct via Ollama) gets ONLY those papers' titles and abstracts,
                numbered [1]..[n], and must answer from them, citing a number after every claim.
  3. Check    - citations pointing at papers it was not given are flagged; the answer lists the sources used.

The model is told to say so when the papers do not answer the question, instead of filling the gap from
memory. Whether it actually sticks to the papers is measured in evals/ (faithfulness).

Use from terminal: .venv/bin/python src/rag.py "What are the main ways to reduce hallucination in LLMs?"
"""

from __future__ import annotations

import argparse
import json
import re
import urllib.request

from common import LLM_MODEL, OLLAMA_URL
from search import Searcher

# Version 2 (see README "Answer faithfulness"). Rules 2-4 target the mistakes found in version 1: citing
# several papers for a claim only one makes, overstating findings, shifting numbers, and crediting one
# paper's method to another. Rule 5 stops the model adding "the papers do not cover X" notes, which an
# earlier draft of this prompt caused in 12 of 20 answers.
SYSTEM_PROMPT = """You are a research assistant that answers questions about AI and machine learning research.

You are given numbered paper abstracts. Answer the question helpfully, using them. Rules:
1. Use ONLY the information in these abstracts. Do not add facts, mechanisms or examples from your own knowledge.
2. After every claim, cite the paper it comes from with its number in square brackets, e.g. [2]. Cite several papers only if each one states the claim.
3. Describe each paper's finding with the same strength the paper uses: a method a paper proposes is not a proven fact, a hypothesis is not a result, and numbers keep their exact meaning ("average", "up to", "on dataset X").
4. Keep each paper's claims with that paper; do not credit one paper's method or result to another.
5. Answer the question directly from what the papers do say. Do not add notes or disclaimers about what the papers do not cover. Only if none of the papers is relevant to the question, say in one sentence that they do not answer it.
6. Be concise: one short paragraph, or up to 5 bullet points for questions that ask for several approaches.
7. Only cite numbers from the list you were given. Do not mention "abstracts" or "the provided papers"; just answer and cite."""

CITATION = re.compile(r"\[(\d+)\]")


def format_sources(papers: list[dict]) -> str:
    return "\n\n".join(
        f"[{i}] {p['title']} ({p['year']}, arXiv:{p['id']})\n{p['abstract']}" for i, p in enumerate(papers, 1)
    )


def call_llm(system: str, user: str, model: str = LLM_MODEL, temperature: float = 0.1) -> str:
    body = {
        "model": model,
        "stream": False,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "options": {"temperature": temperature, "num_ctx": 8192},
        "keep_alive": "10m",
    }
    req = urllib.request.Request(f"{OLLAMA_URL}/api/chat", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.load(resp)["message"]["content"].strip()


class RAG:
    def __init__(self, searcher: Searcher | None = None, k: int = 6, mode: str = "rerank"):
        self.searcher = searcher or Searcher()
        self.k = k
        self.mode = mode

    def answer(self, question: str, year_from: int | None = None, year_to: int | None = None) -> dict:
        papers = self.searcher.search(question, self.k, self.mode, year_from, year_to)
        if not papers:
            return {"question": question, "answer": "No matching papers found.", "sources": [], "cited": [],
                    "invalid_citations": []}
        user = f"Papers:\n\n{format_sources(papers)}\n\nQuestion: {question}"
        text = call_llm(SYSTEM_PROMPT, user)
        cited = sorted({int(n) for n in CITATION.findall(text)})
        return {
            "question": question,
            "answer": text,
            "sources": [{k: p[k] for k in ("id", "title", "year", "abstract")} for p in papers],
            "cited": [n for n in cited if 1 <= n <= len(papers)],
            "invalid_citations": [n for n in cited if not 1 <= n <= len(papers)],
        }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--from", dest="year_from", type=int)
    ap.add_argument("--to", dest="year_to", type=int)
    ap.add_argument("--table", default="papers")
    a = ap.parse_args()
    out = RAG(Searcher(a.table)).answer(a.question, a.year_from, a.year_to)
    print(out["answer"], "\n")
    for i, s in enumerate(out["sources"], 1):
        mark = "*" if i in out["cited"] else " "
        print(f"{mark}[{i}] {s['title']} ({s['year']}) https://arxiv.org/abs/{s['id']}")
    if out["invalid_citations"]:
        print("WARNING: cited papers that were not given:", out["invalid_citations"])


if __name__ == "__main__":
    main()
