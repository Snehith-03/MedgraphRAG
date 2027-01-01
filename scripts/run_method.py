"""Run one retrieval method end-to-end (retrieve -> 1 LLM call -> answer) on the 100 eval questions.
Same pool, same prompt, same LLM, same k for every method; only retrieval differs.

  python scripts/run_method.py flat
  python scripts/run_method.py tree-faithful     # paper-style: greedy (beam=1), tag-summary scoring
  python scripts/run_method.py tree-tuned        # centroid scoring, beam=10 (chosen on the DEV set)
Options: --fresh (bypass the LLM cache: real calls, valid latency)  --limit N
Output: results/exp_<method>.jsonl and a printed summary.
"""
import json
import os
import pickle
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, "src")
from medrag.baseline import FlatRAG
from medrag.data import DATA_DIR, build_pool_chunks, load_pool, load_questions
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
    tree = pickle.load(open(DATA_DIR / "tagtree.pkl", "rb"))  # paper's all-pairs merge rule
    cfg = {"tree-faithful": dict(mode="summary", beam=1), "tree-tuned": dict(mode="centroid", beam=10)}[method]
    rag = TreeRAG(chunks, emb, llm, tree, k=K, target_size=10, **cfg)
print(f"{method} | {len(questions)} questions | pool {len(pool)} abstracts | k={K} | {llm.provider}/{llm.model} | fresh={fresh}")

tag = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else ""  # e.g. --tag rep1 keeps EXP-003 files intact
out = Path(os.environ.get("MEDRAG_RESULTS_DIR", "results")) / f"exp_{method}{'_' + tag if tag else ''}.jsonl"
rows = []
with out.open("w", encoding="utf-8") as f:
    for i, q in enumerate(questions, 1):
        r = rag.answer(q["question"])
        r.update(pubid=q["pubid"], gold=q["final_decision"], correct=r["prediction"] == q["final_decision"],
                 gold_abstract_retrieved=q["pubid"] in r["retrieved_pubids"])
        r["extra"] = {k: v for k, v in r["extra"].items() if k != "node_summaries"}
        rows.append(r)
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
        if i % 20 == 0:
            print(f"  {i}/{len(questions)}", flush=True)

n = len(rows)
real = [r["latency_s"] for r in rows if not r["cached"]]
conf = Counter((r["gold"], r["prediction"]) for r in rows)
print("\n=== SUMMARY ===")
print(f"accuracy:                {sum(r['correct'] for r in rows) / n:.3f}  ({sum(r['correct'] for r in rows)}/{n})")
print(f"gold abstract retrieved: {sum(r['gold_abstract_retrieved'] for r in rows) / n:.3f}")
print(f"comparisons / query:     {sum(r['comparisons'] for r in rows) / n:.0f}")
print(f"LLM calls / query:       {sum(r['llm_calls'] for r in rows) / n:.2f}  ({len(real)} real calls, {n - len(real)} cached)")
if real:
    q = statistics.quantiles(real, n=10) if len(real) >= 10 else [max(real)]
    print(f"latency (real calls, s): median {statistics.median(real):.2f} | p90 {q[-1]:.2f} | max {max(real):.2f}")
print("confusion (gold -> pred):", {f"{g}->{p}": c for (g, p), c in sorted(conf.items())})
print("predictions:", dict(Counter(r["prediction"] for r in rows)), "| gold:", dict(Counter(r["gold"] for r in rows)))
print(f"raw results: {out}")
