"""C3 figures, drawn straight from the result files (0 LLM calls). Static PNGs, light mode, one hue.
  python scripts/make_figures.py        -> results/fig_accuracy.png, results/fig_cost.png
Figure 1: accuracy of every run (dot plot) so the run-to-run spread is visible next to the gaps between methods.
Figure 2: cost per query, two panels because the units differ (LLM calls on a log axis; local comparisons on a linear axis).
"""
import glob
import json
import math
import statistics
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "src")

# ---- palette: validated with the dataviz validator (single series, light surface) ----
BLUE, INK, INK2, GRID, AXIS, SURFACE = "#257de0", "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "text.color": INK, "axes.edgecolor": AXIS,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK, "figure.facecolor": SURFACE,
                     "axes.facecolor": SURFACE})

METHODS = [("flat", "Flat embedding RAG"), ("tree-tuned", "Tag tree, tuned"), ("tree-faithful", "Tag tree, paper-style greedy")]
YES_BASELINE = 0.53


def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


runs = {}
for m, _ in METHODS:
    files = sorted(set(glob.glob(f"results/exp_{m}.jsonl") + glob.glob(f"results/exp_{m}_*.jsonl")))
    runs[m] = [r for r in (load(f) for f in files) if len(r) == 100]


def style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


# ------------------------------------------------------------------ figure 1: accuracy
# Left panel: set A (the first 100 questions; every run of every method). Right panel: set B (100 NEW questions,
# one run each of flat and tuned tree, frozen settings; EXP-014). Same x range so the panels are comparable.
setb = {m: (load(f"results/set_b/exp_{m}.jsonl") if Path(f"results/set_b/exp_{m}.jsonl").exists() else None)
        for m in ("flat", "tree-tuned")}
have_b = all(v is not None and len(v) == 100 for v in setb.values())
yes_b = None
if have_b:
    g = [r["gold"] for r in setb["flat"]]
    yes_b = max(g.count(x) for x in set(g)) / len(g)


def panel(ax, data, baseline, baseline_label, rows_to_draw):
    style(ax)
    for row, (m, label) in enumerate(METHODS):
        y = len(METHODS) - 1 - row
        if m not in rows_to_draw:
            ax.text(0.66, y, "not run on this set", ha="center", va="center", fontsize=9, color=INK2, style="italic")
            continue
        accs = [sum(r["correct"] for r in rows) / len(rows) for rows in data[m]]
        k = sum(r["correct"] for r in data[m][0])
        lo, hi = wilson(k, 100)
        ax.plot([lo, hi], [y, y], color=AXIS, linewidth=2, solid_capstyle="round", zorder=1)  # first run's 95% interval
        for i, a in enumerate(accs):  # small fixed vertical offsets so identical scores do not hide each other
            ax.scatter(a, y + (i - (len(accs) - 1) / 2) * 0.13, s=70, color=BLUE, edgecolor=SURFACE, linewidth=1.5, zorder=3)
        mean = statistics.mean(accs)
        ax.text(0.785, y, f"mean {mean:.2f}\n{len(accs)} run{'s' if len(accs) > 1 else ''}", va="center", ha="left", fontsize=9, color=INK, linespacing=1.3)
    ax.axvline(baseline, color=INK2, linewidth=1, linestyle=(0, (4, 3)), zorder=2)
    ax.text(baseline - 0.008, len(METHODS) - 0.45, baseline_label, ha="right", va="bottom", fontsize=8.6, color=INK2,
            bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.5))
    ax.set_xlim(0.2, 0.9)
    ax.set_ylim(-0.6, len(METHODS) - 0.2)
    ax.set_xticks([0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])


n_panels = 2 if have_b else 1
fig, axes = plt.subplots(1, n_panels, figsize=(11.2 if have_b else 8.6, 3.9), sharey=True, squeeze=False)
axes = axes[0]
panel(axes[0], runs, YES_BASELINE, f'always "yes": {YES_BASELINE:.2f}', {m for m, _ in METHODS})
axes[0].set_yticks(range(len(METHODS)))
axes[0].set_yticklabels([lbl for _, lbl in reversed(METHODS)], fontsize=10.5)
axes[0].set_title("Set A: the first 100 questions", fontsize=10.5, loc="left", color=INK, pad=8)
axes[0].set_xlabel("Accuracy (100 questions)", fontsize=10)
gap_a = statistics.mean(sum(r["correct"] for r in rows) / 100 for rows in runs["flat"]) - \
    statistics.mean(sum(r["correct"] for r in rows) / 100 for rows in runs["tree-tuned"])
if have_b:
    panel(axes[1], {m: [setb[m]] for m in setb}, yes_b, f'always most common label: {yes_b:.2f}', {"flat", "tree-tuned"})
    axes[1].set_title("Set B: 100 new questions, never used before", fontsize=10.5, loc="left", color=INK, pad=8)
    axes[1].set_xlabel("Accuracy (100 questions)", fontsize=10)
    gap_b = sum(r["correct"] for r in setb["flat"]) / 100 - sum(r["correct"] for r in setb["tree-tuned"]) / 100
    title = (f"Flat RAG led the tuned tag tree by {gap_a * 100:.0f} points on set A, but "
             + (f"trailed it by {abs(gap_b) * 100:.0f} points on new set B" if gap_b < 0 else f"led by {gap_b * 100:.0f} points on new set B"))
    fig.text(0.015, 0.965, title, fontsize=12.5, fontweight="bold", va="top")
    fig.text(0.015, 0.905, "Each dot is one full run; grey line = 95% interval of the first run (Wilson). Same LLM, prompt and frozen settings. "
             "The paper-style tree is clearly lower on set A.", fontsize=8.8, color=INK2, va="top")
    fig.subplots_adjust(left=0.2, right=0.985, top=0.76, bottom=0.17, wspace=0.05)
else:
    fig.text(0.015, 0.965, f"Flat RAG leads the tuned tag tree by about {gap_a * 100:.0f} points; the paper-style tree is clearly lower",
             fontsize=12.5, fontweight="bold", va="top")
    fig.text(0.015, 0.905, "Each dot is one full run. Grey line = 95% interval for a single 100-question run (Wilson).", fontsize=8.8, color=INK2, va="top")
    fig.subplots_adjust(left=0.235, right=0.985, top=0.76, bottom=0.17)
fig.savefig("results/fig_accuracy.png", dpi=200)
plt.close(fig)

# ------------------------------------------------------------------ figure 2: cost per query
try:
    from medrag.data import load_pool
    n_pool = len(load_pool())
except Exception:
    n_pool = 1100  # pool size used in EXP-003; only needed for the extrapolated scan dot
scan = load("results/llm_scan_check.jsonl")
n_small = round(sum(r["llm_calls"] for r in scan) / len(scan))  # measured calls/query = N of the small pool

comps = {m: sum(r["comparisons"] for r in runs[m][0]) / 100 for m, _ in METHODS}
calls = {m: sum(r["llm_calls"] for r in runs[m][0]) / 100 for m, _ in METHODS}
rows = [(m, lbl) for m, lbl in METHODS] + [("scan", "LLM scan, repo-style\n(our reimplementation)")]

fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.4, 4.1), gridspec_kw={"width_ratios": [1.25, 1]})
fig.subplots_adjust(left=0.215, right=0.985, top=0.76, bottom=0.17, wspace=0.12)
for ax in (a1, a2):
    style(ax)
    ax.set_ylim(-0.6, len(rows) - 0.4)
ypos = {k: len(rows) - 1 - i for i, (k, _) in enumerate(rows)}

# panel A: LLM calls per query, log axis, lollipops
a1.set_xscale("log")
a1.set_xlim(0.7, 6000)
for m, _ in METHODS:
    y, v = ypos[m], calls[m]
    a1.plot([0.7, v], [y, y], color=BLUE, linewidth=2, solid_capstyle="round", zorder=2)
    a1.scatter(v, y, s=70, color=BLUE, edgecolor=SURFACE, linewidth=1.5, zorder=3)
    a1.text(v * 1.35, y, f"{v:.0f}", va="center", fontsize=10)
y = ypos["scan"]
a1.plot([n_small, n_pool], [y, y], color=BLUE, linewidth=1.6, linestyle=(0, (3, 3)), zorder=2)
a1.scatter(n_small, y, s=70, color=BLUE, edgecolor=SURFACE, linewidth=1.5, zorder=3)
a1.scatter(n_pool, y, s=70, color=SURFACE, edgecolor=BLUE, linewidth=2, zorder=3)
a1.text(n_small, y + 0.33, f"{n_small} measured\n(pool of {n_small})", ha="center", va="bottom", fontsize=8.6, color=INK2)
a1.text(n_pool, y + 0.33, f"about {n_pool:,} extrapolated\n(pool of {n_pool:,})", ha="center", va="bottom", fontsize=8.6, color=INK2)
a1.set_yticks([ypos[k] for k, _ in rows])
a1.set_yticklabels([lbl for _, lbl in rows], fontsize=10)
a1.set_xticks([1, 10, 100, 1000])
a1.set_xticklabels(["1", "10", "100", "1,000"])
a1.set_xlabel("LLM calls per query (log scale)", fontsize=10)

# panel B: local similarity comparisons, linear axis, thin bars from zero
a2.set_xlim(0, 4300)
for m, _ in METHODS:
    y, v = ypos[m], comps[m]
    a2.barh(y, v, height=0.34, color=BLUE, zorder=2)
    a2.text(v + 60, y, f"{v:,.0f}", va="center", fontsize=10)
a2.text(40, ypos["scan"], "no embedding search: every stored summary\ngoes to the LLM (see left)", va="center", fontsize=8.6, color=INK2)
a2.set_yticks([])
a2.set_xticks([0, 1000, 2000, 3000, 4000])
a2.set_xticklabels(["0", "1,000", "2,000", "3,000", "4,000"])
a2.set_xlabel("Similarity comparisons per query (local dot products)", fontsize=10)

fig.text(0.015, 0.965, "A tag-tree query costs 1 LLM call; an LLM scan costs about one call per stored summary", fontsize=12.5, fontweight="bold", va="top")
fig.text(0.015, 0.895, "Solid dots are measured. The hollow dot is arithmetic from the measured per-query count (calls grow in step with the pool size), not a run.\n"
         "Comparisons are cheap local arithmetic, so the tree's 7x saving there is not a speed claim.", fontsize=8.8, color=INK2, va="top")
fig.savefig("results/fig_cost.png", dpi=200)
plt.close(fig)
print("written: results/fig_accuracy.png, results/fig_cost.png")
