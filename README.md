# What is AI research working on?

A map of ~660,000 AI and machine-learning papers from arXiv: which topics exist, which are rising or fading,
semantic search over all of them, and an answer feature that cites real papers. Built entirely with free,
local tools: no paid APIs, no API keys.

**Live demo:** https://squarerb.github.io/AiResearch/ (map, trends, in-browser search over all 660k papers, saved example answers)

## What it does

| Part | How |
|---|---|
| **Data pipeline** | Streams the 5.8 GB arXiv metadata dump (3.28M papers), keeps papers in AI/ML categories (cs.AI, cs.LG, cs.CL, cs.CV, cs.NE, cs.MA, stat.ML), drops withdrawn papers and stub abstracts, flattens LaTeX line breaks, dates each paper by its first version. 659,961 papers kept. |
| **Embeddings** | `BAAI/bge-small-en-v1.5` (33M params) on the Mac GPU (Apple MPS, fp16) turns each title + abstract into 384 numbers. |
| **Topics** | k-means into 150 topics, grouped into 20 broad areas (agglomerative clustering of topic centres). Topics are described with c-TF-IDF keywords; names were drafted by a local LLM and then reviewed by hand (`src/pipeline/label_fixes.json`; the LLM drafts are kept as `llm_label`). |
| **Trends** | Each topic's share of each year's AI papers; growth = share in 2025–26 vs 2022–23. |
| **Map** | UMAP projects the embeddings to 2-D; rendered with deck.gl (WebGL), zoomable from areas down to single papers. |
| **Search** | LanceDB (embedded vector database): IVF-PQ vector index + BM25 full-text index, combined with Reciprocal Rank Fusion (hybrid search), then a cross-encoder reranker (`bge-reranker-base`) re-reads the top 20. |
| **In-browser search** | The website embeds the query in the browser (transformers.js, same model) and scans 1-bit-quantized vectors of all papers (32 MB instead of 1 GB). |
| **RAG answers** | Hybrid search + reranker retrieves 6 papers; `qwen3:4b-instruct` (via Ollama, local) answers only from them, citing [n] after each claim. Citations to papers it was not given are flagged. |
| **Evaluation** | Search: known-item test set (Hit@k, MRR, index recall vs exact). Answers: per-sentence faithfulness rated by the small model itself, by a second larger LLM, and blind-spot-checked by a human, reporting agreement between all three. |

## Results

### What the field is doing

Share of all AI papers in 2025–26 compared with 2022–23 (topics with at least 40 papers a year in 2022–23):

| Rising fastest | Change | Fading fastest | Change |
|---|---|---|---|
| LLM Agents and Memory | ×20 | COVID-19 Detection from Chest Scans | −88% |
| Gaussian Splatting | ×13 | Generative Adversarial Networks (GANs) | −83% |
| KV Cache and Efficient LLM Inference | ×11 | COVID-19 Epidemics and Social Media | −78% |
| LLM Safety and Refusals | ×10 | Parsing and Named-Entity Recognition | −72% |
| LLM Agent Planning and Workflows | ×9 | Learning with Limited or Noisy Labels | −70% |

AI papers per year grew from ~6,600 (2015) to ~138,000 (2026).

### Search (300 questions, one known right paper each)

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

### Answer faithfulness (25 questions: 20 on AI topics, 5 deliberately off-topic)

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

## Run it yourself

Needs Python 3.12, Node 18+, [Ollama](https://ollama.com), ~10 GB free disk. Tested on an Apple M5 with 16 GB RAM.

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
ollama pull qwen3:4b-instruct
# download arxiv-metadata-oai-snapshot.json from Kaggle (Cornell-University/arxiv) into data/raw/

.venv/bin/python src/pipeline/filter_clean.py   # 1. filter + clean      (~20 s)
.venv/bin/python src/pipeline/embed.py          # 2. embeddings          (~1 h on an M-series Mac)
./run_after_embedding.sh                        # 3-5. topics, index, web data, evals, site build
```

Ask questions live:

```bash
cd src && ../.venv/bin/python rag.py "What are the main ways to reduce hallucination in LLMs?"
../.venv/bin/python search.py "making LLMs cite their sources" --from 2023   # default mode: rerank
```

Website: `cd web && npm install && npm run dev`. Deploy to GitHub Pages: `npm run build && npx gh-pages -d dist --dotfiles --nojekyll` (`--dotfiles` ships `web/public/.gitignore`, which stops the repo's `/data/` ignore rule from dropping the site's data folder).

## Project layout

```
src/pipeline/filter_clean.py   1. raw arXiv dump -> cleaned AI/ML papers
src/pipeline/embed.py          2. papers -> embeddings
src/pipeline/topics.py         3. clustering, keywords, 2-D map, yearly trends
src/pipeline/label_topics.py   3b. topic and area names (local LLM)
src/pipeline/build_index.py    4. LanceDB table + vector and full-text indexes
src/pipeline/export_web.py     5. compact files for the static website
src/search.py                  vector / keyword / hybrid / rerank search
src/rag.py                     answers with citations
evals/                         test sets, evaluation scripts, results
web/                           the website (Vite + deck.gl + transformers.js)
```

## Limitations

- Topics come from abstracts only, and k-means gives every paper exactly one topic, even when it spans two.
- Growth compares shares of AI papers, so a topic can "fade" while its paper count still rises.
- The answer model is small (4B parameters): about 1 in 4–5 cited sentences overstates or adds to its source, and about 1 in 50 is not supported. Prompt rules helped only a little; a larger answer model is the next thing to try.
- The second judge is also an LLM; the human spot-check (10 sentences) is small. More hand labels would tighten the agreement estimates.
- The website's search uses 1-bit vectors and vector search only; the full hybrid search runs locally.
