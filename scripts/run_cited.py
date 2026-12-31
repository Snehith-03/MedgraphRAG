"""C4 step 1: generate cited answers for one retrieval method (1 LLM call per query) and save them.
Checking is separate and free:  python scripts/check_saved.py results/cited_<method>.jsonl

  python scripts/run_cited.py flat --limit 10 --fresh      (trial)
  python scripts/run_cited.py flat [--fresh]               (full 100 questions)
  python scripts/run_cited.py tree-tuned [--fresh]
Output: results/cited_<method>.jsonl
"""
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, "src")
from medrag.baseline import FlatRAG
from medrag.cited import answer_cited
from medrag.data import build_pool_chunks, load_pool, load_questions
from medrag.embed import Embedder
from medrag.llm import LLM
from medrag.treerag import TreeRAG

method = sys.argv[1]
fresh = "--fresh" in sys.argv
limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
K = 5

pool = load_pool()
chunks = build_pool_chunks(pool)
questions = load_questions()[:limit]
llm = LLM()
llm.use_cache = not fresh
emb = Embedder()
if method == "flat":
    rag = FlatRAG(chunks, emb, llm, k=K)
else:
    tree = pickle.load(open("data/processed/tagtree.pkl", "rb"))
    rag = TreeRAG(chunks, emb, llm, tree, k=K, target_size=10, mode="centroid", beam=10)
print(f"{method} | {len(questions)} questions | pool {len(pool)} abstracts | k={K} | fresh={fresh}")

rows = []
out = Path("results") / f"cited_{method}.jsonl"
with out.open("w", encoding="utf-8") as f:  # written row by row so a crash never loses finished answers
    for i, q in enumerate(questions, 1):
        r = answer_cited(rag, q["question"])
        r["pubid"], r["gold"] = q["pubid"], q["final_decision"]
        r["correct"] = r["decision"] == q["final_decision"]
        r["gold_abstract_retrieved"] = q["pubid"] in r["retrieved_pubids"]
        rows.append(r)
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()
        if i % 20 == 0:
            print(f"  {i}/{len(questions)}", flush=True)

n = len(rows)
real = [r["latency_s"] for r in rows if not r["cached"]]
print("\n=== GENERATION SUMMARY ===")
print(f"decision accuracy: {sum(r['correct'] for r in rows) / n:.3f} ({sum(r['correct'] for r in rows)}/{n}); "
      f"unparsed {sum(r['decision'] == 'unparsed' for r in rows)}")
print(f"answers with >=1 evidence line: {sum(bool(r['evidence']) for r in rows)}/{n}")
print(f"LLM calls/query: {sum(r['llm_calls'] for r in rows) / n:.2f} | predictions {dict(Counter(r['decision'] for r in rows))}")
if real:
    print(f"latency (real calls): median {np.median(real):.2f}s | p90 {np.percentile(real, 90):.2f}s")
print(f"saved: {out}   -> now run: python scripts/check_saved.py {out}")
