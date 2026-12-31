"""Run the flat-RAG baseline on the 100 questions and log per-question results.
Run from repo root:  python scripts/run_baseline.py [k] [limit]
Output: results/baseline_flat_k{k}_{provider}.jsonl  (+ summary printed)
"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, "src")
from medrag.baseline import FlatRAG
from medrag.data import build_chunks, load_questions
from medrag.embed import Embedder
from medrag.llm import LLM

k = int(sys.argv[1]) if len(sys.argv) > 1 else 5
limit = int(sys.argv[2]) if len(sys.argv) > 2 else None

questions = load_questions()[:limit]
chunks = build_chunks(load_questions())  # the pool is ALWAYS all 100 abstracts
llm = LLM()
rag = FlatRAG(chunks, Embedder(), llm, k=k)
print(f"{len(questions)} questions | {len(chunks)} chunks | k={k} | {llm.provider}/{llm.model}")

out = Path("results") / f"baseline_flat_k{k}_{llm.provider}.jsonl"
out.parent.mkdir(exist_ok=True)
rows = []
with out.open("w", encoding="utf-8") as f:
    for i, q in enumerate(questions, 1):
        r = rag.answer(q["question"])
        r.update(pubid=q["pubid"], gold=q["final_decision"],
                 correct=r["prediction"] == q["final_decision"],
                 gold_abstract_retrieved=q["pubid"] in r["retrieved_pubids"])
        rows.append(r)
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
        if i % 10 == 0:
            print(f"  {i}/{len(questions)} done")

n = len(rows)
real = [r for r in rows if not r["cached"]]
print("\n=== SUMMARY ===")
print(f"accuracy:                {sum(r['correct'] for r in rows) / n:.3f}  (n={n})")
print(f"gold abstract retrieved: {sum(r['gold_abstract_retrieved'] for r in rows) / n:.3f}  (recall@{k}, by abstract)")
print(f"LLM calls / query:       {sum(r['llm_calls'] for r in rows) / n:.2f}")
print(f"latency / query (s):     {sum(r['latency_s'] for r in rows) / n:.2f}  "
      f"({len(real)} real calls, {n - len(real)} cached; cached answers are not representative)")
print("gold labels:             ", dict(Counter(r["gold"] for r in rows)))
print("predictions:             ", dict(Counter(r["prediction"] for r in rows)))
print(f"raw results: {out}")
