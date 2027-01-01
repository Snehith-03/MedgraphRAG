# Report outline (draft)

Audience: the student writing the final-year report, and the examiners who will read it. Each chapter names the
files that already hold its evidence, so writing is mostly assembling. Anything marked TODO is not done yet.

## 1. Introduction
- Problem: an LLM alone hallucinates and cannot cite; RAG fixes this; flat RAG ignores structure.
- MedGraphRAG (the base paper) adds a graph and a tag hierarchy searched top-down ("U-Retrieval").
- Gap found in the public repo: no tag hierarchy in the files read, and one LLM call per stored summary (docs/REPO_AUDIT.md).
- Pitch: faithful tag-tree retrieval, cheap and checkable, using only free resources.
- Contributions: C1 tag-tree retrieval, C3 evaluation harness, C4 citation-support check. C2 dropped (D010, with reasons).

## 2. Background
- RAG in three steps: retrieve, augment, generate. Embeddings and cosine similarity.
- The paper's method, Sec 2.2-2.3: tagging, agglomerative clustering with a dynamic threshold, U-Retrieval cost 1+1+4..6 LLM calls (D007).
- NLI for checking claims against text (premise, hypothesis, entail/neutral/contradict).
- TODO: related-work paragraph. Do not claim novelty of NLI citation checking (established technique); search before writing.

## 3. System design (one paragraph + one diagram per component)
| Component | Files | Decision log |
|---|---|---|
| LLM client: cache, rate limit, retries, call counter | src/medrag/llm.py | D005, docs/API_LIMITS.md |
| Data and pool (100 eval + 1,000 distractors), dev set | src/medrag/data.py, scripts/build_pool.py, build_dev.py | D004, D006 |
| Flat RAG baseline | src/medrag/baseline.py | D006 |
| Tag tree (MeSH tags, merge rule, search modes) | src/medrag/tagtree.py, treerag.py | D007 |
| Cited answers and parser | src/medrag/cited.py | EXP-004 |
| Support checker (NLI, sentence windows) | src/medrag/support.py | D008, D011 |
| LLM-scan cost check (our reimplementation) | src/medrag/llmscan.py | EXP-009 |

## 4. Experimental setup
- Data: PubMedQA pqa_labeled (MIT per HF metadata; dataset-card licence section unverified, D004). 100 questions, seed 42; 53 yes / 35 no / 12 maybe, so always-"yes" = 0.53.
- Pool of 1,100 abstracts (3,685 chunks); 200-question dev set built from distractors for retrieval design only (no labels).
- One LLM for every method (gemini-3.5-flash-lite, temperature 0). Metrics: accuracy, gold-abstract retrieved, comparisons, LLM calls per query, latency (successful request time only).
- Statistics: exact McNemar for paired comparisons; the noise floor from EXP-007.
- Honesty rules: configs frozen on dev before the eval run; every row reported; first 5 eval questions seen while fixing the prompt (D006).

## 5. Results (headline number, then the caveat that goes with it)
| Exp | Finding | Caveat to state in the same sentence |
|---|---|---|
| EXP-001 | Flat RAG 0.72 on a 100-abstract pool | pool too easy (recall 1.00); single run |
| EXP-002 | Paper-style greedy tree keeps the gold abstract 28-36%; tuned centroid beam-10 keeps 97% | tuned variant chosen on dev; does not beat flat on retrieval |
| EXP-003 | Flat 0.64, tree-tuned 0.58 (p=0.18), tree-faithful 0.37 (p<0.001 worse); after repeats (EXP-013) flat mean 0.62 vs tuned 0.57 on set A (gap 5 points); on 100 NEW questions (EXP-014) flat 0.65 vs tuned 0.67; over 200 questions the gap is +0.015, interval -0.018 to +0.048 | tuned tree is ~7x fewer comparisons; comparisons are cheap local dot products |
| EXP-004/005/008 | Cited sentences supported 0.96 (flat) and 0.96 (tree-tuned) with the fixed splitter; random-passage control 0/142 and 1/144 | controls show wrong sources are caught, not subtle distortions |
| EXP-006/008/011 | Checker vs a human on 40 stratified pairs: 32/40 as first entered (kappa 0.55), 34/40 after the human reviewed disagreements; 22/23 on 23 fresh pairs labelled by Claude only | one human labeller; hard cases over-sampled, not an accuracy figure; the human reviewed after seeing model labels, so quote the "as entered" numbers as the independent ones |
| EXP-007 | Same setup run 3 times: 0.64, 0.61, 0.61; ~12% of answers flip between runs | corrected the earlier +/-0.08 guess; EXP-001's 0.72 is above all three |
| EXP-009 | Scan makes N calls/query (20 measured; ~1,100 extrapolated for our pool) vs 1 for the tree | reimplementation, not the repo's code; calls = N by construction; extrapolation is arithmetic |

## 6. Discussion and limitations (write these plainly; examiners reward it)
- Retrieval is not the accuracy bottleneck: PubMedQA contexts omit the conclusion, capping accuracy near 0.6-0.67 even with the right abstract.
- The tuned tag tree is not distinguishable from flat embedding RAG on accuracy: flat led by 5 points on set A, the tree led by 2 on a new set B, and over 200 questions the gap is 1.5 points with an interval that includes zero (EXP-013, EXP-014); its real advantage is cost against an LLM scan.
- Not built: bottom-up refinement and LLM-generated query tags (the largest faithfulness gap); our "1 call" variant is not full U-Retrieval (D007).
- One LLM, one dataset, one run per config for the tree; free-tier data may be used by the provider, so only public data was sent.
- Checker: single non-independent labeller; unmeasured on subtle distortions.

## 7. Conclusion and future work
- What is established: the faithful tree fails with free tags and a tuned variant recovers it; per-call cost versus an LLM scan; a checker that rejects wrong sources.
- TODO future work: more human labellers, bottom-up refinement and query tags (bounded), second LLM, repeats of the tree runs, replay demo.

## Appendices
- A: decisions D001-D011. B: experiment log EXP-001..009. C: how to reproduce (README). D: licences (D009).

## Viva preparation: claims you may make, and the evidence behind each
| You may say | Evidence | Do NOT say |
|---|---|---|
| "I reimplemented the tag-tree idea cheaply on free resources" | repo, 19 tests | "it beats the paper" or "it beats flat RAG" |
| "The paper-style greedy search fails on free MeSH tags; a tuned search recovers it" | EXP-002/003 | "the paper's method is wrong" |
| "A tag-tree query costs 1 LLM call; an LLM scan costs about N" | EXP-003, EXP-009 | "I measured 1,100 calls" (it is extrapolated) |
| "The checker rejects wrong sources" | controls 0/142, 3/142 | "the checker is validated on a large human benchmark" (one labeller, 40 pairs) |
| "Run-to-run noise is about 3 points of accuracy" | EXP-007 | "differences under ~6 points are real" |
Likely questions: why one LLM call is a fair cost metric; what cosine similarity measures; why complete linkage stalls
at 123 top nodes; why accuracy is capped; what NLI entailment means; what MIT licence allows.
