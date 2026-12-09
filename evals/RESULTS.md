# Detailed evaluation results

The full numbers behind the README. Scripts are in this folder; raw outputs are in `results/`.

## Search (300 questions, one known right paper each)

Questions were written by the local LLM from sampled papers (2 per topic, 2015+), paraphrasing rather than
copying the title (on average 21% of title words reused). A hit means the source paper is in the top k
among all 659,961 papers.

| Mode | Hit@1 | Hit@5 | Hit@10 | MRR | Median latency |
|---|---|---|---|---|---|
| Keyword (BM25) | 25.3% | 41.0% | 48.7% | 0.325 | 7 ms |
| Vector (bge-small, IVF-PQ) | 26.7% | 45.0% | 52.0% | 0.349 | 14 ms |
| Hybrid (RRF) | 31.3% | 52.3% | 62.7% | 0.405 | 31 ms |
| Reranker alone, on the hybrid top 20 | 28.3% | 51.3% | 60.7% | 0.380 | ~0.4 s |
| **Hybrid + reranker, blended (default)** | **32.0%** | **56.3%** | **65.0%** | **0.413** | 0.4 s |
| Website: 1-bit vectors in the browser | 20.0% | 34.3% | 42.0% | 0.264 | ~0.6 s |

- Hybrid search beats either method alone by 11–14 points of Hit@10: the two fail on different questions.
- **The reranker on its own made results worse.** It is a cross-encoder trained on general web search, and it
  is fooled by shared words across fields (for "how to train *retrieval* models" it ranked a physics paper on
  "phase *retrieval*" first). Blending its ranking with the hybrid ranking (RRF again) keeps what each gets
  right: +4 points of Hit@5 over hybrid. Blend settings were chosen from 4 tried on this same test set, so the
  gain may be slightly optimistic.
- The IVF-PQ index returns 93.7% of the exact top-10 (recall@10), at a fraction of the cost of comparing against every paper.
- The website's 1-bit vectors are 32× smaller (32 MB for every paper) and cost 10 points of Hit@10 against full vector search.
- Known-item search is strict: with 660k papers, many results that "miss" are still relevant papers on the same question.

## Answer faithfulness (25 questions: 20 on AI topics, 5 deliberately off-topic)

Each answer is split into sentences; every sentence with a citation is checked against the cited
abstracts and rated SUPPORTED, PARTIAL (overstates, adds unstated detail, or shifts a number) or
UNSUPPORTED.

**Step 1: can we trust the judge?** The first version's answers (93 cited sentences) were rated three ways:

| Rated by | Sentences | Supported | Partial | Unsupported |
|---|---|---|---|---|
| qwen3:4b-instruct, judging its own answers | 93 | 92.5% | 7.5% | 0% |
| Claude, a larger and different LLM, reading every sentence against its sources | 93 | 73.1% | 22.6% | 4.3% |
| A person, blind to both AI labels (spot-check) | 10 | – | – | – |

| Agreement | |
|---|---|
| Human vs Claude | **8/10 (80%)**: both disagreements were PARTIAL vs UNSUPPORTED |
| Human vs Qwen self-judge | **4/10 (40%)**: Qwen was more lenient every time |
| Claude vs Qwen | 70/93 (75%): 22 of 23 disagreements are Qwen rating more leniently |

The small model grading itself is too generous (self-preference bias), so the Claude labels are used as
the reference below. (The spot-check sample deliberately over-includes flagged sentences, so its own label
split is not representative; it only measures agreement.)

**Step 2: improve, and re-measure.** The errors in version 1 were mostly: crediting one paper's finding to
another, presenting a hypothesis as a result, shifting numbers ("up to 96%" for an *average* of 96%) and
once contradicting the source. Version 2 adds the reranker to retrieval and prompt rules aimed at exactly
these (`src/rag.py`). A first draft of the new prompt made the model append "the papers do not cover…"
notes to 12 of 20 answers; that rule was replaced before the final run.

| Answers rated by Claude | Fully supported | Partial | Unsupported | In-scope questions wrongly refused | Off-topic declined |
|---|---|---|---|---|---|
| Version 1 (hybrid search, original prompt) | 73.1% | 22.6% | 4.3% | 0 / 20 | 5 / 5 |
| Prompt change only (same papers as v1) | 74.0% | 24.0% | 2.0% | 0 / 20 | 5 / 5 |
| **Version 2 (reranker + new prompt)** | **76.4%** | 21.7% | **1.9%** | 0 / 20 | 5 / 5 |

A modest gain: unsupported claims halved and fully supported rose ~3 points, with no extra refusals and
similar answer length (149 → 163 words). With only ~100 sentences per run, a 3-point change is within noise;
the halving of unsupported claims (4 → 2) is a small count too. Remaining errors are mostly the 4B model
citing the wrong paper for a true fact, which prompting barely fixes; a larger answer model is the next lever.

Other answer metrics (version 2): 100% of citations point at a paper the model was given; 84.1% of answer
sentences carry a citation. The Qwen self-judge rated version 2 at 86.8% supported and agreed with Claude on
82% of sentences.

Labels: `evals/results/rag_review.csv` (version 2), `rag_review_baseline.csv` (version 1, with the human
spot-check) and `prompt_ab_v2_labels.csv` (prompt-only test); `evals/judge_agreement.py [file]` recomputes
agreement.
