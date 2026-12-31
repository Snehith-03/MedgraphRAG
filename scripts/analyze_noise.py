"""Run-to-run noise of the SAME flat-RAG configuration (EXP-003 flat + two repeats, all with real calls).
Run from repo root:  python scripts/analyze_noise.py
"""
import itertools
import json
import math

NAMES = {"run A (EXP-003)": "results/exp_flat.jsonl", "run B (rep1)": "results/exp_flat_rep1.jsonl",
         "run C (rep2)": "results/exp_flat_rep2.jsonl"}
runs = {k: [json.loads(l) for l in open(p, encoding="utf-8")] for k, p in NAMES.items()}
n = len(next(iter(runs.values())))
assert all(len(r) == n for r in runs.values())
assert all([x["pubid"] for x in a] == [x["pubid"] for x in next(iter(runs.values()))] for a in runs.values())

print("accuracy per run:", {k: round(sum(x["correct"] for x in v) / n, 2) for k, v in runs.items()})
accs = [sum(x["correct"] for x in v) / n for v in runs.values()]
print(f"range of accuracy across identical runs: {min(accs):.2f} to {max(accs):.2f} (spread {max(accs) - min(accs):.2f})")

same_chunks = sum(len({tuple(r[i]["retrieved_chunk_ids"]) for r in runs.values()}) == 1 for i in range(n))
print(f"questions where all 3 runs retrieved identical chunks: {same_chunks}/{n} (retrieval is deterministic)")

names = list(runs)
for a, b in itertools.combinations(names, 2):
    same_pred = sum(x["prediction"] == y["prediction"] for x, y in zip(runs[a], runs[b]))
    only_a = sum(x["correct"] and not y["correct"] for x, y in zip(runs[a], runs[b]))
    only_b = sum(y["correct"] and not x["correct"] for x, y in zip(runs[a], runs[b]))
    k = only_a + only_b
    p = min(1.0, 2 * sum(math.comb(k, i) for i in range(min(only_a, only_b) + 1)) / 2 ** k) if k else 1.0
    print(f"{a} vs {b}: identical predictions on {same_pred}/{n}; correctness flips: {only_a}+{only_b}; McNemar p={p:.2f}")

all_same = sum(len({r[i]["prediction"] for r in runs.values()}) == 1 for i in range(n))
all_correct_same = sum(len({r[i]["correct"] for r in runs.values()}) == 1 for i in range(n))
print(f"questions with the SAME prediction in all 3 runs: {all_same}/{n}")
print(f"questions whose right/wrong status never changed: {all_correct_same}/{n}; flipped at least once: {n - all_correct_same}")
