"""C3 final table: one script that turns the per-question result files into the headline comparison.
  python scripts/make_results_table.py            (0 LLM calls; re-run whenever a new run file appears)
Reads results/exp_<method>.jsonl and any repeats results/exp_<method>_<tag>.jsonl (written by run_method.py --tag).
Writes results/summary_table.md and prints it. Uses only what is in the files; nothing is typed in by hand.
"""
import glob
import json
import math
import statistics
from pathlib import Path

METHODS = [("flat", "Flat embedding RAG"), ("tree-tuned", "Tag tree, tuned (centroid, beam 10)"),
           ("tree-faithful", "Tag tree, paper-style greedy")]
YES_BASELINE = 0.53  # always answering "yes" on the 100 sampled questions (53 yes / 35 no / 12 maybe)


def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def wilson(k, n, z=1.96):
    """95% confidence interval for a proportion (better than the plain +/- formula for n = 100)."""
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def mcnemar_p(a, b):
    """Exact two-sided McNemar p-value on paired correct/incorrect; also returns the two discordant counts."""
    only_a = sum(x["correct"] and not y["correct"] for x, y in zip(a, b))
    only_b = sum(y["correct"] and not x["correct"] for x, y in zip(a, b))
    n = only_a + only_b
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2 ** n) if n else 1.0
    return only_a, only_b, p


runs = {}
for m, _ in METHODS:
    files = sorted(set(glob.glob(f"results/exp_{m}.jsonl") + glob.glob(f"results/exp_{m}_*.jsonl")))
    runs[m] = [(Path(f).stem.replace(f"exp_{m}", "").lstrip("_") or "run 1", load(f)) for f in files]
    runs[m] = [(t, r) for t, r in runs[m] if len(r) == 100]  # skip partial / smoke files

out = ["| Method | Runs | Accuracy per run | Mean accuracy | 95% CI (first run) | Gold abstract retrieved | "
       "Comparisons / query | LLM calls / query | Latency median / p90 (s) |", "|---|---|---|---|---|---|---|---|---|"]
for m, label in METHODS:
    if not runs[m]:
        continue
    accs = [sum(r["correct"] for r in rows) / len(rows) for _, rows in runs[m]]
    first = runs[m][0][1]
    k = sum(r["correct"] for r in first)
    lo, hi = wilson(k, len(first))
    real = [r["latency_s"] for r in first if not r["cached"]]
    lat = (f"{statistics.median(real):.2f} / {statistics.quantiles(real, n=10)[-1]:.2f}" if len(real) >= 10 else "n/a")
    out.append(f"| {label} | {len(runs[m])} | {', '.join(f'{a:.2f}' for a in accs)} | {statistics.mean(accs):.3f} | "
               f"{lo:.2f} to {hi:.2f} | {sum(r['gold_abstract_retrieved'] for r in first) / len(first):.2f} | "
               f"{sum(r['comparisons'] for r in first) / len(first):.0f} | {sum(r['llm_calls'] for r in first) / len(first):.2f} | {lat} |")

scan = Path("results/llm_scan_check.jsonl")
if scan.exists():
    s = load(scan)
    out.append(f"| Repo-style LLM scan (our reimplementation, **{len(s)} queries on a 20-abstract pool**) | 1 | not compared | "
               f"not compared | n/a | {sum(r['scan_hit'] for r in s)}/{len(s)} | n/a | "
               f"**{sum(r['llm_calls'] for r in s) / len(s):.0f} measured (N=20); about 1,100 extrapolated for N=1,100** | "
               f"{sum(r['wall_s'] for r in s) / len(s):.0f} s per query wall time, free-tier spaced |")

out += ["", f"Always answering \"yes\" scores {YES_BASELINE:.2f}. Every method row uses the same questions, the same LLM and prompt, k=5.", "",
        "**Paired comparisons on the first run of each method (exact McNemar, two-sided):**", ""]
if runs["flat"]:
    base = runs["flat"][0][1]
    for m, label in METHODS[1:]:
        if runs[m]:
            a, b, p = mcnemar_p(base, runs[m][0][1])
            ptxt = "< 0.001" if p < 0.001 else f"= {p:.3f}"
            out.append(f"- flat vs {label}: only flat correct {a}, only {m} correct {b}, p {ptxt}")
    reps = runs["flat"]
    if len(reps) >= 2:
        out += ["", "**Run-to-run noise (flat RAG, identical setup):**", ""]
        for i in range(len(reps)):
            for j in range(i + 1, len(reps)):
                a, b, p = mcnemar_p(reps[i][1], reps[j][1])
                same = sum(x["prediction"] == y["prediction"] for x, y in zip(reps[i][1], reps[j][1]))
                out.append(f"- {reps[i][0]} vs {reps[j][0]}: identical predictions on {same}/100, p = {p:.2f}")
    tuned = runs["tree-tuned"]
    if len(tuned) >= 2:
        out += ["", "**Run-to-run noise (tag tree, tuned, identical setup):**", ""]
        for i in range(len(tuned)):
            for j in range(i + 1, len(tuned)):
                a, b, p = mcnemar_p(tuned[i][1], tuned[j][1])
                same = sum(x["prediction"] == y["prediction"] for x, y in zip(tuned[i][1], tuned[j][1]))
                out.append(f"- {tuned[i][0]} vs {tuned[j][0]}: identical predictions on {same}/100, p = {p:.2f}")
        out += ["", "**Tag tree (tuned) repeats vs the flat repeats, on mean accuracy:**", "",
                f"- tree-tuned mean {statistics.mean(sum(r['correct'] for r in rows) / 100 for _, rows in tuned):.3f} over {len(tuned)} runs "
                f"vs flat mean {statistics.mean(sum(r['correct'] for r in rows) / 100 for _, rows in reps):.3f} over {len(reps)} runs"]

text = "\n".join(out) + "\n"
Path("results/summary_table.md").write_text(text, encoding="utf-8")
print(text)
print("written: results/summary_table.md")
