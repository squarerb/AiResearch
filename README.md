# What is AI research working on?

I wanted to see what AI researchers are actually working on, so I took every AI and machine-learning
paper on arXiv (about 660,000 of them), grouped them into topics, and tracked which topics are growing
and which are fading. I also built a search over all of them and a small assistant that answers
questions using real papers and cites them.

Everything runs for free on my laptop: no paid APIs and no API keys.

**Data:** a one-off snapshot of arXiv, with papers up to 3 December 2026. It doesn't update with new papers yet,
and 2026 is missing its last few weeks.

**Try it:** https://squarerb.github.io/AiResearch/

## What I found

Comparing each topic's share of AI papers in 2025–26 with 2022–23:

| Growing fastest | | Fading fastest | |
|---|---|---|---|
| LLM agents and memory | ×20 | COVID-19 detection from chest scans | −88% |
| Gaussian splatting (3D) | ×13 | GANs | −83% |
| Making LLM inference faster (KV cache) | ×11 | COVID-19 and social media | −78% |
| LLM safety | ×10 | Parsing and named-entity recognition | −72% |

AI papers per year went from about 6,600 in 2015 to about 138,000 in 2026.

## How it works

1. **Clean the data.** Filter the 3.3 million papers in the arXiv dataset down to the 660k AI/ML ones.
2. **Turn papers into numbers.** A small open-source model ([bge-small](https://huggingface.co/BAAI/bge-small-en-v1.5))
   converts each abstract into an *embedding*, a list of numbers where similar papers get similar numbers.
   This took about an hour on my Mac's GPU.
3. **Find topics.** Cluster the embeddings into 150 topics in 20 broad areas. A local AI model suggested
   names for them, and I reviewed and fixed the names by hand.
4. **Draw the map.** Squash the embeddings into 2-D so papers on similar subjects sit near each other.
5. **Search.** Combine keyword search and meaning-based search, then let a second model re-check the top
   results. This finds the right paper more often than either kind of search alone.
6. **Answer questions.** A small local language model (Qwen3 4B, run with [Ollama](https://ollama.com))
   gets the 6 best-matching papers and answers using only those, citing them like [1], [2].

The website does the search right in your browser, using a compressed copy of all the embeddings (32 MB),
so it can be hosted for free on GitHub Pages.

## How well does it work?

I didn't want to just say "it works", so I tested it.

**Search.** I made a test of 300 questions, each written about one specific paper, and checked whether
search finds that paper. It does in the top 10 results **65%** of the time (keyword search alone: 49%).
That sounds low, but it's a tough test: one exact paper out of 660,000, and the results that "miss" are
usually still relevant papers.

**Answers.** I checked every sentence of the assistant's answers against the papers it cited:

- At first the AI model graded *its own* answers and said 92.5% of the sentences were fully supported.
  That seemed too good. So a second, larger AI model rechecked every sentence, and I labelled a sample myself
  without seeing either AI's labels. I agreed with the second model 8 times out of 10, but with the
  self-grading one only 4 out of 10. **Lesson: don't let a model grade its own homework.**
- Using the more trustworthy grades, I then improved the system (better search, plus prompt rules aimed at
  the mistakes I saw). Fully supported sentences went from **73% to 76%** and unsupported ones from
  **4.3% to 1.9%**. It also correctly refused all 5 off-topic questions (like "best sourdough recipe").
- One prompt change backfired: it made the model add pointless "the papers don't cover…" notes to most
  answers. I caught it because I was also tracking refusals and answer length, not just the score, so I removed that rule.

All the details are in [evals/RESULTS.md](evals/RESULTS.md).

## Limitations

- Topics are based on abstracts only, and each paper gets exactly one topic.
- A "fading" topic has a smaller *share* of papers; it may still be growing in absolute numbers.
- The answer model is small, so about 1 in 4–5 of its sentences still overstates or slightly
  changes what a paper says. A bigger model would be the next thing to try.
- The website's search is a simpler version than the full one that runs on my laptop.

## Built with

Python, PyTorch, sentence-transformers, scikit-learn, UMAP, LanceDB, Ollama, Vite, deck.gl and transformers.js.

## Run it yourself

You need Python 3.12, Node 18+, [Ollama](https://ollama.com) and about 10 GB of free disk space.

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
ollama pull qwen3:4b-instruct
# download arxiv-metadata-oai-snapshot.json from Kaggle (Cornell-University/arxiv) into data/raw/

.venv/bin/python src/pipeline/filter_clean.py   # clean the data (~20 s)
.venv/bin/python src/pipeline/embed.py          # embeddings (~1 h)
./run_after_embedding.sh                        # topics, search index, tests, website data
```

Then:

```bash
cd src
../.venv/bin/python search.py "making LLMs cite their sources"
../.venv/bin/python rag.py "What are the main ways to reduce hallucination in LLMs?"
```

Website: `cd web && npm install && npm run dev`. To publish it:
`npm run build && npx gh-pages -d dist --dotfiles --nojekyll`.
