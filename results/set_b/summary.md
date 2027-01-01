**Set B alone (100 new questions, one run per method, same frozen settings as set A):**

| Method | Accuracy | 95% interval (Wilson) | Gold abstract retrieved | Comparisons / query |
|---|---|---|---|---|
| Flat RAG | 0.65 (65/100) | 0.55 to 0.74 | 0.99 | 3691 |
| Tag tree, tuned | 0.67 (67/100) | 0.57 to 0.75 | 0.97 | 547 |

Always answering the most common label would score 0.49 on set B.
Paired, set B: only flat correct 1, only tree correct 3, exact McNemar p = 0.625.

**Gap = flat minus tree-tuned, per question (positive means flat is better):**

| Sample | Mean gap | Bootstrap 95% interval over questions |
|---|---|---|
| set A, 100 questions (mean of 3 runs each) | +0.050 | -0.003 to +0.107 |
| set B, 100 questions (1 run each) | -0.020 | -0.060 to +0.020 |
| **A + B together, 200 questions** | **+0.015** | **-0.018 to +0.048** |

Paired McNemar on 200 questions (first run of set A + run of set B): only flat correct 11, only tree correct 7, p = 0.481.

The intervals treat the questions as the sample; they do not model LLM noise separately (EXP-007 measured it at about 3 points).
