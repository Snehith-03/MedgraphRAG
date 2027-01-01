"""Flat RAG vs the tuned tag tree on set B alone, and on set A + set B together (200 questions). Zero LLM calls.

  python scripts/analyze_set_b.py

Reads results/exp_flat*.jsonl and results/exp_tree-tuned*.jsonl (set A, three runs each) and
results/set_b/exp_flat.jsonl and results/set_b/exp_tree-tuned.jsonl (set B, one run each). Writes results/set_b/summary.md.
Only the standard library is used.
"""
import glob
import json
import math
import random
import sys
from pathlib import Path


def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def wilson(k, n, z=1.96):
    if not n:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def mcnemar(a, b):
    """Exact two-sided McNemar on paired booleans a, b. Returns (only a right, only b right, p)."""
    only_a = sum(x and not y for x, y in zip(a, b))
    only_b = sum(y and not x for x, y in zip(a, b))
    m, k = only_a + only_b, min(only_a, only_b)
    p = min(1.0, 2 * sum(math.comb(m, i) for i in range(k + 1)) / 2 ** m) if m else 1.0
    return only_a, only_b, p


def bootstrap_gap(d, resamples=10000, seed=0):
    """Mean of per-question gaps d, with a bootstrap 95% interval over questions."""
    rng = random.Random(seed)
    n = len(d)
    boots = sorted(sum(rng.choice(d) for _ in range(n)) / n for _ in range(resamples))
    return sum(d) / n, boots[int(0.025 * resamples)], boots[int(0.975 * resamples)]


def correct(rows):
    return [bool(r["correct"]) for r in rows]


def main():
    a_flat = [load(f) for f in sorted(set(glob.glob("results/exp_flat.jsonl") + glob.glob("results/exp_flat_*.jsonl")))]
    a_tree = [load(f) for f in sorted(set(glob.glob("results/exp_tree-tuned.jsonl") + glob.glob("results/exp_tree-tuned_*.jsonl")))]
    b_flat, b_tree = load("results/set_b/exp_flat.jsonl"), load("results/set_b/exp_tree-tuned.jsonl")
    assert len(a_flat) == len(a_tree) and all(len(r) == 100 for r in a_flat + a_tree), "set A runs are incomplete"
    assert len(b_flat) == len(b_tree) == 100, "set B runs are incomplete"
    assert [r["pubid"] for r in b_flat] == [r["pubid"] for r in b_tree], "set B runs cover different questions"

    out = []
    gold = [r["gold"] for r in b_flat]
    maj = max(gold.count(x) for x in set(gold)) / len(gold)
    out += ["**Set B alone (100 new questions, one run per method, same frozen settings as set A):**", "",
            "| Method | Accuracy | 95% interval (Wilson) | Gold abstract retrieved | Comparisons / query |", "|---|---|---|---|---|"]
    for name, rows in (("Flat RAG", b_flat), ("Tag tree, tuned", b_tree)):
        k = sum(correct(rows))
        lo, hi = wilson(k, 100)
        out.append(f"| {name} | {k / 100:.2f} ({k}/100) | {lo:.2f} to {hi:.2f} | "
                   f"{sum(r['gold_abstract_retrieved'] for r in rows) / 100:.2f} | "
                   f"{sum(r['comparisons'] for r in rows) / 100:.0f} |")
    fa, ta, pb = mcnemar(correct(b_flat), correct(b_tree))
    out += ["", f"Always answering the most common label would score {maj:.2f} on set B.",
            f"Paired, set B: only flat correct {fa}, only tree correct {ta}, exact McNemar p = {pb:.3f}."]

    # combined: per question gap = (flat correct rate) - (tree correct rate); set A averages its 3 runs, set B has 1 run
    dA = [sum(r[i]["correct"] for r in a_flat) / len(a_flat) - sum(r[i]["correct"] for r in a_tree) / len(a_tree) for i in range(100)]
    dB = [float(b_flat[i]["correct"]) - float(b_tree[i]["correct"]) for i in range(100)]
    gA, loA, hiA = bootstrap_gap(dA)
    gB, loB, hiB = bootstrap_gap(dB)
    g, lo, hi = bootstrap_gap(dA + dB)
    out += ["", "**Gap = flat minus tree-tuned, per question (positive means flat is better):**", "",
            "| Sample | Mean gap | Bootstrap 95% interval over questions |", "|---|---|---|",
            f"| set A, 100 questions (mean of 3 runs each) | {gA:+.3f} | {loA:+.3f} to {hiA:+.3f} |",
            f"| set B, 100 questions (1 run each) | {gB:+.3f} | {loB:+.3f} to {hiB:+.3f} |",
            f"| **A + B together, 200 questions** | **{g:+.3f}** | **{lo:+.3f} to {hi:+.3f}** |"]
    fa2, ta2, p2 = mcnemar(correct(a_flat[0]) + correct(b_flat), correct(a_tree[0]) + correct(b_tree))
    out += ["", f"Paired McNemar on 200 questions (first run of set A + run of set B): only flat correct {fa2}, only tree correct {ta2}, p = {p2:.3f}.",
            "", "The intervals treat the questions as the sample; they do not model LLM noise separately (EXP-007 measured it at about 3 points)."]
    text = "\n".join(out) + "\n"
    Path("results/set_b/summary.md").write_text(text, encoding="utf-8")
    print(text)
    print("written: results/set_b/summary.md")


if __name__ == "__main__":
    sys.exit(main())
