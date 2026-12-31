"""C3 cost check: run the repo-style LLM scan on a TINY pool and count the real calls.
  python scripts/run_llm_scan.py [n_queries] [n_abstracts]      (defaults: 5 queries, 20 abstracts)
Pool = the gold abstracts of the first n_queries eval questions + random distractors (seed 7), shuffled (seed 11).
Per query it makes N rating calls (N = abstracts in the pool). Compared with local embedding search over the SAME pool.
Quota: n_queries * n_abstracts real calls (100 by default). Writes results/llm_scan_check.jsonl.
"""
import json
import random
import sys
import time

sys.path.insert(0, "src")
from medrag.data import load_pool, load_questions
from medrag.embed import Embedder
from medrag.llm import LLM
from medrag.llmscan import scan

n_q = int(sys.argv[1]) if len(sys.argv) > 1 else 5
n_abs = int(sys.argv[2]) if len(sys.argv) > 2 else 20

pool, questions = load_pool(), load_questions()[:n_q]
gold = {q["pubid"] for q in load_questions()}
rng = random.Random(7)
distract = rng.sample([p for p in pool if p["pubid"] not in gold], n_abs - n_q)
by_id = {p["pubid"]: p for p in pool}
mini = [by_id[q["pubid"]] for q in questions] + distract
random.Random(11).shuffle(mini)
summaries = [p["contexts"][0] for p in mini]  # first section = our stand-in for a stored summary
print(f"{n_q} queries | mini-pool N={len(mini)} abstracts | repo formula Q+N+2 = {1 + len(mini) + 2} calls/query (Q=1)")

emb = Embedder()
chunk_text = [(d, t) for d, p in enumerate(mini) for t in p["contexts"]]
chunk_vec = emb.encode([t for _, t in chunk_text])

llm = LLM()  # cached; real calls are counted in llm.stats
rows = []
with open("results/llm_scan_check.jsonl", "w", encoding="utf-8") as f:
    for i, q in enumerate(questions, 1):
        calls_before, t0 = llm.stats["calls"], time.perf_counter()
        s = scan(llm, q["question"], summaries)
        wall = time.perf_counter() - t0
        qv = emb.encode([q["question"]])[0]
        sims = chunk_vec @ qv
        best_chunk = int(sims.argmax())
        flat_doc = chunk_text[best_chunk][0]
        row = {"pubid": q["pubid"], "scan_pick": mini[s["best"]]["pubid"], "flat_pick": mini[flat_doc]["pubid"],
               "scan_hit": mini[s["best"]]["pubid"] == q["pubid"], "flat_hit": mini[flat_doc]["pubid"] == q["pubid"],
               "llm_calls": s["llm_calls"], "real_calls": llm.stats["calls"] - calls_before, "unparsed": s["unparsed"],
               "n_top_tied": s["n_top_tied"], "request_s": round(s["request_s"], 2), "wall_s": round(wall, 1),
               "scores": s["scores"]}
        rows.append(row)
        f.write(json.dumps(row) + "\n")
        print(f"  q{i}: scan hit={row['scan_hit']} (tied at top: {row['n_top_tied']}) | flat hit={row['flat_hit']} | "
              f"calls {row['llm_calls']} (real {row['real_calls']}) | wall {row['wall_s']}s | unparsed {row['unparsed']}", flush=True)

n = len(rows)
print("\n=== SUMMARY ===")
print(f"LLM calls/query (scan):   {sum(r['llm_calls'] for r in rows) / n:.1f}  (N = {len(mini)}; repo formula Q+N+2 = {len(mini) + 3})")
print(f"real calls this run:      {llm.stats['calls']} | cache hits {llm.stats['cache_hits']}")
print(f"scan picked gold abstract: {sum(r['scan_hit'] for r in rows)}/{n} | embedding search: {sum(r['flat_hit'] for r in rows)}/{n}")
print(f"wall time per query:      {sum(r['wall_s'] for r in rows) / n:.0f}s (includes the 4.1 s free-tier spacing) | "
      f"model request time per query {sum(r['request_s'] for r in rows) / n:.0f}s")
print(f"unparsed ratings: {sum(r['unparsed'] for r in rows)} | prompt tokens {llm.stats['prompt_tokens']} | output tokens {llm.stats['output_tokens']}")
