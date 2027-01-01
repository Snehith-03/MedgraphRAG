# EXPERIMENTS
One entry per run. Never edit numbers after the fact; add a correction note instead.

Template:
## EXP-NNN title
- Goal:
- Config (model, embedder, k, dataset subset, seed):
- Metrics: accuracy / LLM calls per query / latency
- Result file: results/...
- Notes / caveats:

(no experiments yet)

## EXP-001 Baseline flat RAG, first full run
- Goal: first reference number for standard RAG on our 100-question PubMedQA sample.
- Config: gemini-3.5-flash-lite, temperature 0, embedder all-MiniLM-L6-v2 (CPU), flat top-k=5, pooled corpus of 325 chunks (all 100 abstracts), prompt v2 (see D006), seed 42 sample, one run only.
- Command: `python scripts/run_baseline.py 5`
- Results (n=100):
  - Accuracy: **0.72** (72/100). Always-"yes" reference: 0.53. Approx. 95% interval from the binomial formula: about +/- 0.09, i.e. roughly 0.63 to 0.81.
  - Confusion (rows = gold; columns = yes / no / maybe): yes 41 / 2 / 10; no 5 / 26 / 4; maybe 6 / 1 / 5. Per-class recall: yes 0.77, no 0.74, maybe 0.42.
  - Predictions: yes 52, no 29, maybe 19. Unparsed: 0.
  - Gold abstract in top-5: 1.00 (100/100).
  - LLM calls per query: 0.95 (95 real calls + 5 served from cache = 1 call per query when nothing is cached).
  - Latency: **NOT VALID for this run.** The client timed the rate-limiter pause (about 4.1 s per call) and 429 retry waits as model latency (median 5.83 s, max 45.72 s). Fixed afterwards in src/medrag/llm.py (timer now covers the successful request only). Valid latency needs a fresh run with the cache bypassed.
- Result file: results/baseline_flat_k5_gemini.jsonl
- Caveats:
  - The first 5 questions were seen during prompt choice (D006); the other 95 were not.
  - Retrieval recall is 1.00 because the pool has only 100 abstracts, so retrieval is easy and this setup cannot separate retrieval methods. The tag-tree vs flat comparison needs a larger pool with distractor abstracts (to be decided with the student).
  - Single run, n=100: differences of a few points between methods are within noise.
  - "maybe" is the weak class (recall 0.42; only 12 gold examples).

## EXP-002 Retrieval-only: flat vs tag tree (NO LLM calls)
- Goal: does descending the tag tree find the gold abstract, and at what comparison cost?
- Config: pool 1100 abstracts / 3685 chunks, MiniLM-L6 embeddings, k=5 chunks, descent stops at <=10 abstracts. Metric: gold abstract among the final top-5 chunks (abstract level); comparisons = similarity computations per query (local numpy dot products, so NOT a latency or LLM-cost measure).
- Script: `python scripts/eval_retrieval.py dev|eval`
- DEV (n=200, used for design):
  flat 0.99 (3685 cmp) | paper-style greedy beam=1: summary 0.32 (145), query-tags 0.33 (149) | beam=3: 0.55 / 0.64 | beam=10: 0.78 / 0.86 (435 / 516) | centroid beam=1/3/10: 0.58 / 0.86 / 0.95 (147 / 227 / 494). Average linkage: worse at every setting (e.g. summary beam=1 0.10).
- EVAL (n=100, held-out, run once after freezing configs; all rows reported):
  flat 0.99 (3685) | summary beam=1 0.36 (146), beam=3 0.63, beam=10 0.76 | tags beam=1 0.28, beam=3 0.70, beam=10 0.85 | centroid beam=1 0.70 (147), beam=3 0.88 (232), beam=10 0.97 (504).
- Diagnosis (dev, greedy): the gold abstract is lost at the FIRST step (choosing among 123 top-layer nodes) in about 60% of queries; later steps lose few. Cause: the paper's all-pairs rule stalls on MeSH tags, so there is no real top layer.
- Honest reading: the faithful greedy tree is a poor retriever here (0.36 vs 0.99 for flat). With beam search and content centroids it recovers to 0.97 with about 7x fewer comparisons than flat, but still not above flat. The tree does not beat flat embedding search on retrieval quality. Its argument is against the repo's one-LLM-call-per-summary scan, not against embedding RAG.
- Caveats: the very first eval-set look (before the dev set existed) showed greedy 0.30-0.40; single run, n=100/200; questions in PubMedQA are close paraphrases of the abstract title, which flatters flat search.

## EXP-003 End-to-end: flat vs tag-tree (3 methods, 100 eval questions, pool of 1100 abstracts)
- Goal: first like-for-like comparison. Same pool, prompt v2, k=5 chunks, gemini-3.5-flash-lite, temperature 0, `--fresh` (cache bypassed, so latency is valid). Only retrieval differs.
- Commands: `python scripts/run_method.py flat|tree-faithful|tree-tuned --fresh`; analysis: `python scripts/analyze_runs.py`
- Results (n=100, one run each):
  | method | accuracy | gold abstract retrieved | comparisons/q | LLM calls/q | latency median / p90 (s) |
  |---|---|---|---|---|---|
  | flat | 0.64 | 0.99 | 3685 | 1.00 | 1.71 / 6.83 |
  | tree-faithful (greedy, tag-summary) | 0.37 | 0.36 | 146 | 1.00 | 1.31 / 6.65 |
  | tree-tuned (centroid, beam 10) | 0.58 | 0.97 | 504 | 1.00 | 1.32 / 11.11 |
  Reference: always-"yes" = 0.53. Repo-style LLM scan over the pool: about Q + N + 2 = 1100+ calls/q (analytic, from the code audit; NOT measured).
- Significance (exact McNemar, paired): flat vs tree-tuned p=0.18 (10 vs 4 questions only one is right): NOT distinguishable. flat vs tree-faithful p<0.001 (36 vs 9): flat clearly better.
- Why accuracy differs: when the gold abstract IS retrieved, accuracy is about the same everywhere (flat 0.65, faithful 0.67, tuned 0.60). Tree-faithful loses because it retrieves the wrong abstract 64% of the time, and then mostly answers "maybe" (61 of 100 predictions).
- Noise: where flat and tree-tuned retrieved identical chunks (60 questions), predictions still differed on 7 (12%). So run-to-run LLM variation alone is about +/-0.05-0.08 here. This also means EXP-001 (0.72, 100-abstract pool) vs flat here (0.64) is NOT shown to be a real drop: the gold-abstract chunk share only moved 0.56 -> 0.50 and noise is of the same size.
- Caveats: single run, n=100 (interval about +/-0.09); "maybe" class has 12 examples; the answer ceiling (~0.65 even with the right abstract) comes from PubMedQA contexts lacking the conclusion, not from retrieval; tree-tuned uses content centroids (a departure, D007); bottom-up refinement and LLM query tags are not implemented; LLM-scan baseline not run.
- Result files: results/exp_flat.jsonl, results/exp_tree-faithful.jsonl, results/exp_tree-tuned.jsonl

## EXP-004 C4: cited answers + automatic citation-support check, flat RAG, 100 questions
- Goal: can a cheap, local checker tell whether each evidence sentence in an answer is backed by the passage it cites?
- Config: flat retrieval (pool 1100, k=5), gemini-3.5-flash-lite, prompt v3 (decision + 1-2 evidence sentences, each ending in a passage number such as [2]); ONE LLM call per query. Checker: cross-encoder/nli-deberta-v3-small (Apache-2.0, trained on SNLI+MNLI, general domain), premise = best sentence or pair of neighbouring sentences from the cited passage(s), supported if P(entailment) >= 0.5 (threshold fixed in advance, not tuned).
- Commands: `python scripts/run_cited.py flat` then `python scripts/check_saved.py results/cited_flat.jsonl`
- Results (n=100 answers, 145 evidence sentences):
  - All 100 answers parsed; all 100 gave evidence lines; 142/145 sentences carried a citation, all citations valid (point at a real retrieved passage).
  - SUPPORTED: 135/142 = 0.95 (approx. 95% interval 0.91-0.99).
  - Negative control (same sentence vs a random passage of another question): 0/142 supported.
  - Hard control (same sentence vs a different passage of the SAME question): 3/142 = 0.02 supported.
  - Answers where every evidence sentence is supported: 90/100.
  - Decision accuracy under this prompt: 0.61 (61/100). Not comparable to EXP-003 (different prompt; difference is within noise).
  - Latency (62 real calls, rest cached from an earlier crashed run): median 4.48 s, p90 13.10 s. Longer than EXP-003 because the answer is longer.
- Reading: the checker reliably separates the right source from a wrong one. The high support rate is mostly because the model copies sentences nearly word for word from the passages, which is easy to support.
- Caveats (important):
  - NOT yet validated against human labels (scripts/make_label_sheet.py and score_labels.py are ready; labels pending). Until then agreement with a person is unknown.
  - Both controls test "wrong source", not "subtly distorted claim". One known miss in the 10-question trial: a claim dropped the qualifier "in adenocarcinoma" and still scored 0.99.
  - "Supported by the cited text" is not "true" and not "correct": supported answers were 0.62 accurate, the 10 not fully supported 0.50 (n=10, too few to conclude anything).
  - Single run, one retrieval method (flat). The tag-tree cited run was done afterwards (EXP-005).
  - An earlier attempt crashed on a network timeout at question 21; the client now retries on timeouts, and answers are saved row by row. The 20 finished answers were reused from the cache, so only those have no valid latency.
- Result file (not committed, contains abstract text): results/cited_flat.jsonl

## EXP-005 C4 on the tag-tree retriever (tree-tuned) vs flat, cited answers, 100 questions
- Goal: does the citation-support result depend on the retrieval method?
- Config: same as EXP-004 (prompt v3, one LLM call/query, NLI checker with sentence windows, threshold 0.5) but retrieval = tree-tuned (content centroid, beam 10). Commands: `python scripts/run_cited.py tree-tuned`, `python scripts/check_saved.py results/cited_tree-tuned.jsonl`.
- Results (n=100 answers, 147 evidence sentences, 144 with a valid citation):
  | | flat (EXP-004) | tree-tuned (EXP-005) |
  |---|---|---|
  | decision accuracy (cited prompt) | 0.61 | 0.60 |
  | cited sentences judged supported | 135/142 = 0.95 | 136/144 = 0.94 |
  | negative control (random passage) supported | 0/142 | 1/144 |
  | hard control (wrong passage, same question) supported | 3/142 | 2/144 |
  | answers with every sentence supported | 90/100 | 89/100 |
- Reading: no measurable difference between retrievers on either accuracy (one question apart) or citation support. A paired significance test was not run because the gap is a single question.
- Caveats: for about 60 of the 100 questions both retrievers returned the same five chunks, so the cached LLM answer is identical by construction (the tree run made only 40 new calls: 0.40 calls/query is a cache effect, not a cost saving; real cost is 1 call/query). Latency median 2.23 s is from those 40 real calls only. Human validation of the checker is still pending (sheet generated, 40 pairs).
- Result file (not committed; contains abstract text): results/cited_tree-tuned.jsonl

## EXP-006 Checker validation against labels written by Claude (NOT human labels)
- IMPORTANT: these 40 labels were written by Claude (the AI assistant that also helped build the checker), at the student's request, from the passage text only and before opening the answer key. They are NOT independent human judgements. Treat this as "agreement with an LLM judge" and do not describe the checker as human-validated until a person labels at least a spot-check sample (suggested: 10-15 of the 40 pairs in data/labels/sheet.csv).
- Setup: data/labels/sheet.csv, 40 pairs from cited_flat.jsonl, deliberately stratified: 23 confident-supported, 10 wrong-source (same question, different passage), 7 checker-unsupported. Rubric: 1 = passage states the claim or clearly implies it; 0 = absent, goes beyond, drops a qualifier, or contradicts. Labels: data/labels/sheet_claude.csv (30 ones, 10 zeros). Score: `python scripts/score_labels.py data/labels/sheet_claude.csv`.
- Results: agreement 32/40 = 0.80, Cohen's kappa 0.56 (this overall figure is NOT an accuracy estimate: the sheet over-samples hard cases).
  - Checker said supported with confidence (23 pairs): label agreed 23/23. Rule of three: with 0 errors in 23, the true error rate could still be up to about 13%.
  - Wrong-source pairs (10): checker rejected 9, accepted 1 (id 1: a borderline pair from the same study; the claim also names surgery types absent from the passage).
  - Checker said not supported (7 pairs): the label said SUPPORTED in all 7, so every flag was a false alarm.
- Diagnosis of the 7 false alarms (src/medrag/support.py): (a) claims that merge facts from NON-adjacent sentences (windows are 1-2 neighbouring sentences); (b) sentence-splitter errors: "no. 1" is cut after "no.", and "relevant.AIM:" has no space after the full stop, so an exact copy scored p=0.00; (c) one compound sentence with several similar numbers.
- Reading: the checker errs on the SAFE side (false alarms, not missed errors). The EXP-004/005 supported rates (0.95/0.94) are probably slight underestimates. No evidence yet about subtle distortions (e.g. a dropped qualifier), because few such claims exist in the sample.
- Not done on purpose: the checker was NOT changed and re-scored on these same 40 pairs (that would be tuning on the validation set). Planned: fix splitter, try 3-sentence windows, then validate on a fresh sheet built from other pairs.

## EXP-007 Run-to-run noise: the SAME flat-RAG configuration run three times
- Goal: measure how much accuracy moves by chance alone (same questions, same pool, same prompt v2, same retrieval, temperature 0, real calls with the cache bypassed).
- Runs: A = EXP-003 flat (0.64), B = `python scripts/run_method.py flat --fresh --tag rep1`, C = same with `--tag rep2`. Analysis: `python scripts/analyze_noise.py`.
- Results (n=100):
  - Accuracy: A 0.64, B 0.61, C 0.61. Spread across identical runs: 0.03 (only three runs, so this is a rough lower bound on the true spread).
  - Retrieval is deterministic: all 100 questions got identical chunks in all 3 runs. All variation comes from the LLM.
  - Per question: two runs gave identical predictions on 87-88 of 100 questions, so about 12% of predictions change between runs even though accuracy barely moves (flips cancel: 7+4, 6+3, 5+5 correctness flips; McNemar p = 0.51-1.00).
  - 82/100 questions had the same prediction in all three runs; 15/100 flipped between right and wrong at least once.
- Reading: single-run accuracy differences of about 3 points or less between methods mean nothing. Per-question noise (12%) is large, so comparisons must be paired and, for the headline methods, repeated. The tag-tree gap in EXP-003 (flat 0.64 vs tuned 0.58) is 6 points from ONE run of the tree; it stays "not significant" (McNemar p = 0.18), and tree-tuned has not been repeated yet.
- Correction to an earlier remark: EXP-003/README said run noise is about +/-0.08. This measurement shows a net accuracy spread of about 0.03 over three runs (per-question flips about 12%). The 0.08 figure came from comparing predictions on identical inputs, which overstated the net effect.
- Possible real effect: EXP-001 (pool of only the 100 eval abstracts) scored 0.72, above all three runs here (0.61-0.64). That gap is larger than the observed noise, so the larger pool (more distractor chunks) probably does lower accuracy, but EXP-001 is one run with a different prompt history, so this is suggestive, not proven.
- Result files: results/exp_flat_rep1.jsonl, results/exp_flat_rep2.jsonl

## EXP-008 Checker fixes: sentence splitter + 3-sentence windows (local only, 0 LLM calls)
**Why:** EXP-006 found 7 false alarms (checker said "not supported", labels said supported). Two causes were
bugs: the splitter cut `no. 1` in half and missed the glued heading `relevant.AIM:`; a third cause was claims that
merge non-adjacent sentences (windows of 2 are too narrow).
**Changes:** (a) splitter fixed, unit-tested (15 tests pass). This is a bug fix, adopted as default.
(b) `span` option: windows of up to N neighbouring sentences. Default stays 2, so EXP-004..006 stay comparable;
span 3 is reported here as a sensitivity row only. Threshold 0.5 unchanged. Code: `src/medrag/support.py`.
**Validation, labels are CLAUDE-written, not human:**
| Pair set | old (legacy split, span 2) | fixed split, span 2 | fixed split, span 3 |
|---|---|---|---|
| Original 40 (NOT independent: they motivated the fixes) | 32/40 agree, kappa 0.56 | 34/40, kappa 0.65 | 36/40, kappa 0.75 |
| Fresh 23 (never used for design) | 22/23, kappa 0.91 | 22/23, kappa 0.91 | 23/23, kappa 1.00 |
Fresh set has only 1 pair the old checker found hard (a claim merging two non-adjacent sentences, fixed by span 3),
so it shows "no regression" but cannot show "improvement" on its own. Fresh-pair borderline labels: ids 5, 17, 19.
Wrong-source pairs: original 10 -> 9 rejected under all three settings (id 1 stays accepted, p 0.59 -> 0.90 at span 3);
fresh 8 -> 8 rejected under all three. No new false accepts from either change.
**Effect on the headline C4 numbers (same saved answers as EXP-004/005, rerun locally):**
| Retriever | Setting | Cited sentences supported | Random-passage control | Wrong passage, same question | Answers fully supported |
|---|---|---|---|---|---|
| flat | old (EXP-004) | 135/142 (0.95) | 0/142 | 3/142 | 90/100 |
| flat | fixed split, span 2 | 137/142 (0.96) | 0/142 | 3/142 | 92/100 |
| flat | fixed split, span 3 | 139/142 (0.98) | 0/142 | 3/142 | 94/100 |
| tree-tuned | old (EXP-005) | 136/144 (0.94) | 1/144 | 2/144 | 89/100 |
| tree-tuned | fixed split, span 2 | 138/144 (0.96) | 1/144 | 2/144 | 91/100 |
| tree-tuned | fixed split, span 3 | 141/144 (0.98) | 1/144 | 2/144 | 94/100 |
**Reading:** the old 0.95 was a slight underestimate, as EXP-006 predicted; both controls did not move, so the gain is
recovered false alarms, not leniency. Flat and tree-tuned remain indistinguishable on C4. The accuracy split between
"fully supported" and "not fully supported" answers uses groups of 6-9 answers, too small to interpret.
**Limits:** one labeller (the model that helped build the checker); 63 labelled pairs in total; no human labels yet;
no subtly distorted claims (e.g. a dropped qualifier) in the samples, so sensitivity to those is still unmeasured.
**Files:** scripts/make_fresh_sheet.py, scripts/compare_checker_configs.py, scripts/check_saved.py --span N.
Label files stay local (they contain abstract text): data/labels/sheet2*.csv.

## EXP-009 Cost check of the repo-style LLM scan, on a tiny pool (100 real Gemini calls)
**What it is:** OUR reimplementation of the public repo's retrieval idea (one LLM rating call per stored summary, best
rating wins; see docs/REPO_AUDIT.md), NOT the repo's own code, which needs Neo4j and GPT-4 and cannot run here.
**Config:** gemini-3.5-flash-lite, temperature 0, cache bypass not needed (all 100 prompts were new). First 5 eval
questions; mini-pool N=20 abstracts = the 5 gold abstracts + 15 random distractors (seed 7), shuffled (seed 11).
"Summary" = the abstract's first section (the repo also compares only a summary's first chunk; no LLM-made summaries).
Five-level rating scale, wording modelled on the audit's description. Code: src/medrag/llmscan.py, scripts/run_llm_scan.py.
**Results (raw: results/llm_scan_check.jsonl):**
| Measure | Value |
|---|---|
| LLM calls per query (scan) | **20 = N** (repo formula Q+N+2 would give 23 with Q=1; the extra 3 are not run here) |
| Real calls / cache hits | 100 / 0; unparsed ratings 0 |
| Gold abstract picked | scan 5/5, local embedding search 5/5 (n=5: says nothing about accuracy) |
| Abstracts tied at the top rating | 1 on every query (the scale did not collapse into ties here) |
| Wall time per query | ~85 s, of which ~17 s is model request time (rest = our 4.1 s free-tier spacing) |
| Tokens | 11,850 prompt + 253 output over 100 calls (~119 in, ~2.5 out per call) |
**Extrapolation (arithmetic from the measured per-call cost, NOT measured; assumes linear growth in N):**
at N=1,100 the scan needs ~1,100 calls/query: ~15 min of model time or ~75 min at the free-tier spacing, per query;
the 500-requests-a-day quota covers about 0.45 queries a day. 100 queries would take ~125 hours of rate-limited calls.
A tag-tree query makes 1 call (EXP-003). So the cost claim in the pitch is "1 call vs about N", with N measured at 20
and extrapolated to 1,100.
**Limits, read before quoting:** calls = N holds by construction, so this run confirms our counter and gives real
per-call time and tokens; it is not independent evidence about the repo. Q=1 assumed (a longer question is split into
several chunks in the repo, adding calls). Five queries, gold always in the pool, one model. The repo's own summaries
are LLM-written and richer than our first-section stand-in, so its accuracy may differ from ours.

## EXP-010 Tag tree (tuned) repeated: one extra identical run, 100 real calls (second repeat still to do)
**Config:** identical to the tuned tag tree in EXP-003 (centroid scoring, beam 10, k=5, same questions, prompt, LLM,
temperature 0), run again with the cache bypassed (`run_method.py tree-tuned --fresh --tag rep1`).
Raw: results/exp_tree-tuned_rep1.jsonl. Table: `python scripts/make_results_table.py` -> results/summary_table.md.
**Results:**
| Run | Accuracy | Gold abstract retrieved | Comparisons / query | LLM calls / query | Latency median / p90 (s) |
|---|---|---|---|---|---|
| tuned, EXP-003 | 0.58 | 0.97 | 504 | 1 | 1.32 / 11.11 |
| tuned, repeat 1 | 0.58 | 0.97 | 504 | 1 | 1.25 / 4.97 |
- Retrieval is deterministic: both runs retrieved identical chunks on 100/100 questions.
- The two tuned runs gave identical predictions on 86/100 questions (about 14% flip, similar to the flat repeats'
  ~12%); the flips cancel in the total (McNemar p = 1.00).
- Paired against the first flat run: tuned run 1 p = 0.18 (10 vs 4), tuned repeat 1 p = 0.15 (9 vs 3). Neither is significant.
- Mean accuracy: tuned 0.580 over 2 runs, flat 0.620 over 3 runs, a 4-point gap.
**Reading:** the tuned tree does not reproduce flat RAG's best run, but no single paired test separates them, and
with 100 questions a 4-point gap is within what noise and sampling can produce. The honest wording stays "not
distinguishable from flat on accuracy, with a point estimate about 4 points lower". A second repeat will complete the set.

## EXP-011 Human validation of the citation checker: one person labels the 40 stratified pairs (local, 0 LLM calls)
**Setup:** the same 40 pairs as EXP-006 (23 real, 10 wrong-source, 7 where the old checker said "not supported"), blind
sheet, labelled by the project's student (1 = the passage states the claim or it clearly follows, 0 = not). The student
did not see the checker's answers (key.json) or Claude's labels while entering the first 24 labels.
**Process, in order (read before quoting any number):**
1. Labels for ids 0-23 entered first and saved untouched. Compared with Claude's labels: 21/24 agree; the 3 differences
   (ids 2, 15, 23) were two verbatim copies of passage sentences and one merged claim. Those differences and the rule
   "supports means the passage says it, even for negative findings" were then explained to the student.
2. Labels for ids 24-39 were entered AFTER that explanation (the rule was clarified, no labels were shown).
3. The student then set ids 2, 15 and 23 to 1, and, after Claude pointed out that the passage never mentions the claim's
   topic, id 24 to 0. Copies: `sheet_human_final.csv` (as entered), `sheet_human_reviewed.csv` (after review). Local only.
**Version "as entered" (the independent one):** 28 ones / 12 zeros. Agrees with Claude on 36/40 (0.90, kappa 0.75).
**Version "after review":** 30 ones / 10 zeros. Identical to Claude's labels on 40/40 by construction (the 4 changes were
exactly the 4 disagreements), so this agreement is NOT independent and must not be quoted as such.
**Checker vs the student's labels** (threshold 0.5 fixed in advance; all settings scored on the same pairs):
| Setting | As entered | After review |
|---|---|---|
| old: legacy splitter, 2-sentence windows (EXP-004..006) | 30/40 (0.75), kappa 0.46 | 32/40 (0.80), kappa 0.56 |
| **default now: fixed splitter, 2-sentence windows** | **32/40 (0.80), kappa 0.55** | **34/40 (0.85), kappa 0.65** |
| fixed splitter, 3-sentence windows | 32/40 (0.80), kappa 0.52 | 36/40 (0.90), kappa 0.75 |
Error types, default setting: as entered 3 too lenient (ids 1, 15, 23) and 5 too strict; after review 1 too lenient (id 1:
a wrong-source pair accepted at p = 0.59, which student and Claude both labelled 0) and 5 too strict (ids 2, 6, 16, 19, 35,
the checker rejecting evidence the student accepts). Ids 15 and 23 were verbatim copies the checker rightly accepted.
By pair type (default, after review): real 23/23, wrong-source 9/10, previously-"not supported" 2/7.
**Reading:**
- The checker agrees with a human on about 80% of this deliberately hard sample (0.80 as entered, 0.85 after review).
  This is not an accuracy figure: the sample over-represents hard cases, and the 100-answer support rates in EXP-008 are
  the better estimate of overall behaviour.
- Its mistakes are mostly false alarms (rejecting good evidence), the safe direction: the 0.96 supported rate is more
  likely an underestimate than an overestimate.
- A human's own first pass differed from the model's labels on 4/40 pairs (10%), so even labelling is noisy; kappa of the
  checker with the human (0.55-0.65) is therefore not far from human-vs-model (0.75) given only 40 pairs.
- The splitter fix and the span-3 idea came from these same 40 pairs, so their gains here are not independent evidence.
  D011 stands: span 3 gains 2 pairs on this set (34 -> 36 after review, 32 -> 32 as entered), too little to change the default.
**Limits:** one human labeller; 40 pairs (stratified, not random); borderline cases decided by one person; first-pass
purity is partial for ids 24-39 (rule clarified before labelling); no subtly distorted claims (dropped qualifier) were
in the sample, so sensitivity to them is still unmeasured.

## EXP-012 Distortion test of the citation checker (rule-made wrong claims, no LLM calls, no human labels)
**Question:** EXP-004 to EXP-011 show the checker rejects wrong *sources*. Does it also reject a *right source with a
subtly wrong claim*? **Method:** `scripts/distortion_test.py --per-type 60` (seed 5). Take the 169 unique cited evidence
sentences from `results/cited_flat.jsonl` and `results/cited_tree-tuned.jsonl`; keep the 163 the default checker judged
supported against their own cited passage. Make a wrong version by one rule-made edit, and check it against the SAME
cited passage. A distorted claim is wrong by construction, so no human label is needed. A harmless edit (lower-case first
letter, drop the final full stop) is the control: it must still be supported. **Config:** default checker (fixed splitter,
2-sentence windows, threshold 0.5), plus 3-sentence windows as a sensitivity row. **Raw output:**
`results/distortion_summary.json` (counts only; no passage text is saved).
| Edit type | n | rejected (good) | 95% interval | still supported (missed) |
|---|---|---|---|---|
| number changed | 58 | 53 | 0.81-0.96 | 5 |
| opposite word | 38 | 35 | 0.79-0.97 | 3 |
| negation inserted | 60 | 51 | 0.74-0.92 | 9 |
| **hedge removed or strengthened (may/could -> will)** | 24 | **3** | 0.04-0.31 | **21** |
| entity swapped (men/women, control/intervention, ...) | 27 | 22 | 0.63-0.92 | 5 |
| harmless edit (control) | 60 | 0 | 0.00-0.06 | 60 (should be supported) |
3-sentence windows: identical except "number changed" 52/58 rejected (6 missed).
**Reading:**
- The checker catches about 80 to 95% of changed numbers, opposite words, inserted negations and swapped entities, and
  it does not reject harmless edits (0/60), so it is not simply rejecting every change.
- **Concrete weakness: it almost never notices a hedge turned into a certainty.** "could compromise" -> "will
  compromise" still scored 0.92; 21 of 24 such edits were accepted. NLI models treat "X could be true" and "X is true"
  as close. A citation that overstates the source would pass this checker.
- It misses roughly 15% of inserted negations (e.g. "significantly greater" -> "not significantly greater" was accepted at 0.85).
- Misses are not uniform: lower-case-first-letter style edits are harmless, but a few misses are edits that change little
  (see limits), so the true miss rate on real distortions is probably a little lower than shown.
**Limits:** rule-made edits, not edits a real model makes; n <= 60 per type, wide intervals; a few edits are weak or
ambiguous (a changed digit inside "HIV-1/2", "2000" -> "4000" inside a date, "control" -> "intervention" in a different
sense, "all subjects were not reliable"), so some "missed" cases are arguably not distortions; the cited passage is the
only premise; one general-domain NLI model; sentences come from answers on one dataset. This measures **sensitivity to
distortions**, not agreement with a human (EXP-011) and not overall support rate (EXP-008).

## EXP-013 Tuned tag tree, second repeat, and a pooled test over all repeated runs (100 LLM calls)
**Question:** EXP-010 left "flat 0.62 (3 runs) vs tuned tree 0.58 (2 runs)" unresolved. Does a third tree run change the
picture, and what do all runs say together? **Config:** identical to EXP-003: `python scripts/run_method.py tree-tuned
--fresh --tag rep2` (centroid search, beam 10, k = 5, same questions, prompt, model; no cache). **Raw file:**
`results/exp_tree-tuned_rep2.jsonl`; table regenerated with `scripts/make_results_table.py` (`results/summary_table.md`).
| Method | Run accuracies | Mean | Gold abstract retrieved | Comparisons | Calls |
|---|---|---|---|---|---|
| flat RAG | 0.64, 0.61, 0.61 | 0.620 | 0.99 | 3685 | 1 |
| tag tree, tuned | 0.58, 0.58, **0.55** | 0.570 | 0.97 | 504 | 1 |
New run: 55/100, predictions yes 47 / maybe 27 / no 26 (gold 53 / 12 / 35), 100 real calls, latency median 1.45 s, p90 3.73 s.
Retrieval was identical to the earlier tree runs (deterministic). Run-to-run: rep2 agrees with the first tree run on 88/100
predictions (McNemar p = 0.51) and with rep1 on 87/100 (p = 0.51).
**Pooled test (new, added to the table script):** per question, (flat runs correct) minus (tree runs correct), both out of 3;
questions are the paired unit.
- mean gap, flat minus tree: **+0.050** accuracy; bootstrap 95% interval over questions **-0.003 to +0.107** (10,000 resamples, seed 0)
- questions where flat was right more often: 14; where the tree was: 8; exact sign test p = 0.286
**Reading:**
- Every flat run (0.61 to 0.64) is above every tree run (0.55 to 0.58), and the pooled gap is 5 points, so the tree's point
  estimate is lower than flat's, and it did not get better with repeats.
- The pooled interval just touches zero and the sign test is not significant, so with 100 questions **we still cannot call it a
  real difference**. Report it as "not distinguishable, with a 5-point lower point estimate for the tree", not as a tie and not
  as a loss. The earlier wording "ties flat" (EXP-003, README) was too generous and is corrected.
- The tree's advantage stays cost: about 7x fewer comparisons, and one LLM call against about 1,100 for the repo-style scan.
- A firmer answer needs more questions (the only way to narrow the interval), not more repeats of the same 100.
**Limits:** the interval and p-value treat the 100 questions as the sample and do not model LLM noise separately; only
three runs per method; one model; one dataset.

## EXP-014 Replication on 100 new questions ("set B"): flat RAG vs tuned tag tree (206 LLM calls, of which 200 are the runs)
**Question:** EXP-013 left flat ahead of the tuned tree by 5 points on set A with an interval that just touched zero. Does
the gap appear on questions the tree settings were never near? **Design:** `scripts/build_set_b.py` draws 100 labelled
PubMedQA questions with seed 43 from the 900 labelled questions not in set A (overlap, duplicate and distractor checks are
asserted in the script). Pool B = those 100 abstracts + the SAME 1,000 distractors as set A's pool (1,100 abstracts, 3,691
chunks). A new tag tree was built on pool B (`MEDRAG_DATA_DIR=data/set_b`, paper's complete-linkage rule; it stalls at 8
layers and 121 top nodes, like set A). **Frozen settings, nothing tuned on set B:** flat RAG, and tree-tuned = centroid
search, beam 10, k = 5, same prompt and model, `--fresh` (no cache). One run per method:
`MEDRAG_DATA_DIR=data/set_b MEDRAG_RESULTS_DIR=results/set_b python scripts/run_method.py <method> --fresh`.
**Raw files:** `results/set_b/exp_flat.jsonl`, `results/set_b/exp_tree-tuned.jsonl`; analysis `scripts/analyze_set_b.py` ->
`results/set_b/summary.md`. **Hygiene:** before the runs, 3 questions per method were run to check the file paths (6 calls);
those answers were seen (1 of 3 correct for each method) but nothing was changed afterwards and the smoke files were deleted.
The two full runs re-asked every question with the cache bypassed.
| Set B, one run | Accuracy | 95% interval | Gold abstract retrieved | Comparisons | Latency median / p90 (s) |
|---|---|---|---|---|---|
| flat RAG | 0.65 (65/100) | 0.55 to 0.74 | 0.99 | 3691 | 3.11 / 4.16 |
| tag tree, tuned | 0.67 (67/100) | 0.57 to 0.75 | 0.97 | 547 | 1.79 / 3.77 |
Label counts on set B: 49 yes, 37 no, 14 maybe (always-yes = 0.49). Paired on set B: only flat correct 1, only tree correct
3, exact McNemar p = 0.625. Predictions: flat yes 46 / maybe 26 / no 28; tree yes 45 / maybe 27 / no 28.
**Gap = flat minus tree, per question, bootstrap 95% interval over questions (10,000 resamples, seed 0):**
| Sample | Mean gap | Interval |
|---|---|---|
| set A, 100 questions (mean of 3 runs each) | +0.050 | -0.003 to +0.107 |
| set B, 100 questions (1 run each) | -0.020 | -0.060 to +0.020 |
| **A + B, 200 questions** | **+0.015** | **-0.018 to +0.048** |
Paired McNemar on 200 questions (first run of set A + the set-B run): only flat correct 11, only tree correct 7, p = 0.481.
**Reading:**
- **The 5-point gap did not replicate.** On new questions the tree was 2 points AHEAD, so the set-A deficit was at least
  partly a feature of those particular 100 questions and not a steady cost of the tree.
- Over all 200 questions the gap is 1.5 points with an interval from -1.8 to +4.8 points. The data are compatible with no
  difference and with flat being a few points better; they rule out a cost much larger than about 5 points (subject to the
  caveat below). Report it as "not distinguishable; at most a few points either way", not as a tie proven and not as a loss.
- This corrects the wording of EXP-013: its 5-point gap was real on set A but should not be read as the tree's accuracy cost.
- Cost is unchanged in kind: about 7x fewer comparisons (547 vs 3691 here) and one LLM call either way.
- Retrieval held up on new questions: the gold abstract was retrieved 0.99 (flat) and 0.97 (tree) of the time.
- Set B accuracy (0.65, 0.67) is a little higher than set A (0.62, 0.57), against a lower always-majority baseline (0.49 vs
  0.53); different questions are not comparable point for point.
**Limits:** one run per method on set B (LLM noise is about 3 points in total accuracy, EXP-007); the intervals treat
questions as the sample and do not model LLM noise separately; set B's tree settings were frozen on set A's dev set, so B is
a fair out-of-sample test of them; same model and dataset; 200 questions still cannot resolve gaps under about 3 points.
