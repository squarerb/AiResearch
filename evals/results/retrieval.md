# Search evaluation (300 questions, known-item)

| Mode | Hit@1 | Hit@5 | Hit@10 | MRR | p50 latency |
|---|---|---|---|---|---|
| vector | 26.7% | 45.0% | 52.0% | 0.349 | 14 ms |
| keyword | 25.3% | 41.0% | 48.7% | 0.325 | 7 ms |
| hybrid | 31.3% | 52.3% | 62.7% | 0.405 | 31 ms |
| rerank | 32.0% | 56.3% | 65.0% | 0.413 | 409 ms |
| browser_1bit | 20.0% | 34.3% | 42.0% | 0.264 | in browser |

Vector index (IVF-PQ) recall@10 vs exact search: **93.7%**
