# What is AI research working on?

I kept seeing claims like "everyone is working on agents now" and wanted to check for myself. So I took
every AI/ML paper on arXiv (around 660k), grouped them into topics and looked at which ones are growing
and which ones are dying off. Along the way I also built a search engine over all the papers and a small
assistant that answers questions from them and cites its sources.

All of it runs locally on my laptop. No paid APIs, no API keys.

Live demo: https://squarerb.github.io/AiResearch/

The data is a one-time arXiv snapshot that goes up to 3 Dec 2026, so it doesn't pick up new papers and
2026 is missing its last few weeks.

## Some things I found

I compared each topic's share of AI papers in 2025–26 against 2022–23.

| Growing | | Shrinking | |
|---|---|---|---|
| LLM agents and memory | ×20 | COVID-19 detection from chest scans | −88% |
| Gaussian splatting (3D) | ×13 | GANs | −83% |
| Faster LLM inference (KV cache) | ×11 | COVID-19 and social media | −78% |
| LLM safety | ×10 | Parsing and named-entity recognition | −72% |

So the agents thing is real. The COVID stuff dropping off isn't surprising, but I didn't expect GANs to
fall that hard. Overall the field went from roughly 6,600 AI papers in 2015 to about 138,000 in 2026.

## How I built it

Here's the whole thing at a glance. Everything on the left runs once on my laptop; the website only
needs the files it spits out.

```mermaid
flowchart LR
  subgraph laptop["On my laptop"]
    A["arXiv dump<br/>3.3M papers"] --> B["Filter + clean<br/>660k AI/ML papers"]
    B --> C["Embed abstracts<br/>bge-small, 384-d"]
    C --> D["Topics<br/>k-means → 150 topics, 20 areas<br/>UMAP 2-D map"]
    C --> E["Search index<br/>LanceDB: vectors + BM25"]
    E --> F["Hybrid search<br/>RRF + reranker"]
    F --> G["RAG answers<br/>Qwen3 4B via Ollama"]
    F --> H["Evals<br/>search hit rate, answer faithfulness"]
    G --> H
  end
  subgraph browser["In your browser (GitHub Pages)"]
    I["Static data files<br/>map, trends, 1-bit vectors"] --> J["Map + charts<br/>deck.gl, SVG"]
    I --> K["Search<br/>transformers.js"]
  end
  D --> I
  C --> I
  G -- "saved example answers" --> I
```

- Started from the full arXiv metadata dump (3.3M papers) and filtered it down to the ~660k AI/ML ones.
- Embedded every abstract with [bge-small](https://huggingface.co/BAAI/bge-small-en-v1.5). Took about an
  hour on my Mac's GPU.
- Clustered the embeddings into 150 topics, grouped into 20 broader areas. I had a local model suggest
  names for each cluster, then went through and fixed a lot of them by hand.
- Used UMAP to get a 2-D map where similar papers end up close together.
- Search is hybrid: keyword search plus embedding search, and then a reranker model reorders the top
  results. This beat both kinds of search on their own.
- For Q&A, Qwen3 4B (running through [Ollama](https://ollama.com)) gets the top 6 papers and has to answer
  only from those, citing them as [1], [2], etc.

The website runs search entirely in the browser using a compressed copy of the embeddings (32 MB), which
is how I can host it for free on GitHub Pages.

## Does it actually work?

I tried to test this properly instead of just eyeballing a few queries.

**Search:** I made 300 test questions, each one written about a specific paper, and checked whether that
paper shows up in the top 10. It does 65% of the time, vs 49% for keyword search alone. That number looks
low but the test is pretty harsh (one exact paper out of 660k), and when it "misses" the results are
usually still relevant.

**Answers:** I checked every sentence of the assistant's answers against the papers it cited.

- My first attempt had the model grade its own answers, and it said 92.5% of sentences were fully
  supported. That seemed way too good. I had a bigger model recheck everything and also labelled a sample
  myself without looking at either model's labels. I agreed with the bigger model 8/10 times and with the
  self-grading one only 4/10. So yeah, don't let a model grade its own homework.
- Using the better grades, I improved retrieval and added some prompt rules targeting the mistakes I was
  seeing. Fully supported sentences went from 73% to 76% and unsupported ones dropped from 4.3% to 1.9%.
  It also refused all 5 off-topic questions I threw at it (e.g. "best sourdough recipe").
- One prompt change made things worse: the model started tacking "the papers don't cover..." onto most
  answers. I only noticed because I was also tracking refusals and answer length, so I dropped that rule.

Full numbers are in [evals/RESULTS.md](evals/RESULTS.md).

## Limitations

- Topics come from abstracts only, and every paper gets exactly one topic.
- "Shrinking" means a smaller share of papers. The topic might still be growing in raw numbers.
- The answer model is small. Roughly 1 in 4–5 sentences still overstates or slightly twists what a paper
  says. A bigger model is the obvious next step.
- Search on the website is a simplified version of what runs locally.

## Stack

Python, PyTorch, sentence-transformers, scikit-learn, UMAP, LanceDB, Ollama, Vite, deck.gl, transformers.js.

## Running it

You'll need Python 3.12, Node 18+, [Ollama](https://ollama.com) and ~10 GB of disk space.

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
ollama pull qwen3:4b-instruct
# get arxiv-metadata-oai-snapshot.json from Kaggle (Cornell-University/arxiv) and put it in data/raw/

.venv/bin/python src/pipeline/filter_clean.py   # filter + clean (~20 s)
.venv/bin/python src/pipeline/embed.py          # embeddings (~1 h)
./run_after_embedding.sh                        # topics, search index, evals, website data
```

Then try:

```bash
cd src
../.venv/bin/python search.py "making LLMs cite their sources"
../.venv/bin/python rag.py "What are the main ways to reduce hallucination in LLMs?"
```

For the website: `cd web && npm install && npm run dev`. To deploy it:
`npm run build && npx gh-pages -d dist --dotfiles --nojekyll`.
