"""Compare the three end-to-end runs: why accuracy differs, and whether differences are beyond noise.
Run from repo root:  python scripts/analyze_runs.py
"""
import json
import math

NAMES = ("flat", "tree-faithful", "tree-tuned")


def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


R = {n: load(f"results/exp_{n}.jsonl") for n in NAMES}
old = load("results/baseline_flat_k5_gemini.jsonl")  # EXP-001: pool of only the 100 eval abstracts


def gold_share(r):
    ids = r["retrieved_chunk_ids"]
    return sum(c.split("_")[0] == str(r["pubid"]) for c in ids) / len(ids)


def acc(rows):
    return sum(r["correct"] for r in rows) / len(rows) if rows else float("nan")


for n, rows in R.items():
    hit = [r for r in rows if r["gold_abstract_retrieved"]]
    miss = [r for r in rows if not r["gold_abstract_retrieved"]]
    print(f"{n:14} accuracy {acc(rows):.2f} | share of retrieved chunks from the gold abstract "
          f"{sum(map(gold_share, rows)) / len(rows):.2f} | acc when gold retrieved {acc(hit):.2f} (n={len(hit)})"
          f" | acc when missed {acc(miss):.2f} (n={len(miss)})")
print(f"EXP-001 (100-abstract pool): accuracy {acc(old):.2f} | gold-abstract chunk share "
      f"{sum(map(gold_share, old)) / len(old):.2f}")


def mcnemar(a, b):
    only_a = sum(x["correct"] and not y["correct"] for x, y in zip(R[a], R[b]))
    only_b = sum(y["correct"] and not x["correct"] for x, y in zip(R[a], R[b]))
    n = only_a + only_b
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2 ** n) if n else 1.0
    print(f"{a} vs {b}: only {a} correct={only_a}, only {b} correct={only_b}, exact McNemar p={p:.3f}")


print()
mcnemar("flat", "tree-tuned")
mcnemar("flat", "tree-faithful")
same = [(x, y) for x, y in zip(R["flat"], R["tree-tuned"]) if x["retrieved_chunk_ids"] == y["retrieved_chunk_ids"]]
agree = sum(x["prediction"] == y["prediction"] for x, y in same)
print(f"\nquestions where flat and tree-tuned retrieved the identical chunks: {len(same)}; "
      f"identical predictions on those: {agree}  (the rest is run-to-run LLM noise)")
