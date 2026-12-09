#!/bin/zsh
# Runs every step after embeddings exist, in order. Each step writes files the next one reads.
set -e
cd "$(dirname "$0")"
PY=.venv/bin/python
echo "== 3. topics";            $PY src/pipeline/topics.py
echo "== 3b. topic names";      $PY src/pipeline/label_topics.py
echo "== 3c. reviewed names"; $PY src/pipeline/apply_label_fixes.py
echo "== 4. search index";      $PY src/pipeline/build_index.py
echo "== 5. website data";      $PY src/pipeline/export_web.py
echo "== eval: question set";   $PY evals/make_retrieval_set.py
echo "== eval: search";         $PY evals/eval_retrieval.py
echo "== eval: answers";        $PY evals/eval_rag.py
echo "== website build";        (cd web && npx vite build)
echo "done"
