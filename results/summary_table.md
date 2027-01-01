| Method | Runs | Accuracy per run | Mean accuracy | 95% CI (first run) | Gold abstract retrieved | Comparisons / query | LLM calls / query | Latency median / p90 (s) |
|---|---|---|---|---|---|---|---|---|
| Flat embedding RAG | 3 | 0.64, 0.61, 0.61 | 0.620 | 0.54 to 0.73 | 0.99 | 3685 | 1.00 | 1.71 / 6.83 |
| Tag tree, tuned (centroid, beam 10) | 3 | 0.58, 0.58, 0.55 | 0.570 | 0.48 to 0.67 | 0.97 | 504 | 1.00 | 1.32 / 11.11 |
| Tag tree, paper-style greedy | 1 | 0.37 | 0.370 | 0.28 to 0.47 | 0.36 | 146 | 1.00 | 1.31 / 6.65 |
| Repo-style LLM scan (our reimplementation, **5 queries on a 20-abstract pool**) | 1 | not compared | not compared | n/a | 5/5 | n/a | **20 measured (N=20); about 1,100 extrapolated for N=1,100** | 85 s per query wall time, free-tier spaced |

Always answering "yes" scores 0.53. Every method row uses the same questions, the same LLM and prompt, k=5.

**Paired comparisons on the first run of each method (exact McNemar, two-sided):**

- flat vs Tag tree, tuned (centroid, beam 10): only flat correct 10, only tree-tuned correct 4, p = 0.180
- flat vs Tag tree, paper-style greedy: only flat correct 36, only tree-faithful correct 9, p < 0.001

**Run-to-run noise (flat RAG, identical setup):**

- run 1 vs rep1: identical predictions on 87/100, p = 0.55
- run 1 vs rep2: identical predictions on 88/100, p = 0.51
- rep1 vs rep2: identical predictions on 88/100, p = 1.00

**Run-to-run noise (tag tree, tuned, identical setup):**

- run 1 vs rep1: identical predictions on 86/100, p = 1.00
- run 1 vs rep2: identical predictions on 88/100, p = 0.51
- rep1 vs rep2: identical predictions on 87/100, p = 0.51

**Tag tree (tuned) repeats vs the flat repeats, on mean accuracy:**

- tree-tuned mean 0.570 over 3 runs vs flat mean 0.620 over 3 runs

**Pooled over all 3 + 3 runs (per-question, paired):**

- mean gap (flat minus tree-tuned): +0.050 accuracy; bootstrap 95% interval over questions -0.003 to +0.107
- questions where flat was right more often: 14; where the tree was: 8; sign test p = 0.286 (the interval and p treat the 100 questions as the sample; they do not model LLM noise separately)
