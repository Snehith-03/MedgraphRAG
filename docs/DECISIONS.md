# DECISIONS
Format: ID, date, decision, why, alternatives rejected.

## D001 Everything on D:
Project, .venv, pip/HF/TEMP caches under d:\MedgraphRAG. Why: C: has ~0.1 GB free. Done via scripts/env.ps1 (session env vars), not global settings.
Rejected: global `setx` of cache variables (changes the whole machine; unnecessary).

## D002 NetworkX for the graph
Why: pure Python, no server, no Docker. Rejected: Neo4j (no Docker, extra setup).

## D003 Scope fixed to C1-C4; UI is stretch
See CLAUDE.md.

## D004 PubMedQA pqa_labeled, 100 questions, seed 42
Source: HF `qiaojin/PubMedQA`, config pqa_labeled (1000 expert-labelled rows). Licence: MIT per HF metadata and the GitHub repo sidebar.
Caveat: the dataset card's own "Licensing Information" section was not verified (a summary of it said "More Information Needed"). The underlying abstracts are PubMed text, so we cite the paper (Jin et al., EMNLP-IJCNLP 2019, pp. 2567-2577) and do not redistribute data (data/ is git-ignored).
Sample: random.Random(42).shuffle of all 1000, first 100. Labels: yes 53, no 35, maybe 12. Majority-class baseline = 53%, so any result must be read against that.
Rejected: pqa_artificial and pqa_unlabeled (not expert-labelled; labels are noisier or absent).

## D005 LLM = Gemini gemini-3.5-flash-lite (primary), Groq gpt-oss-20b (backup)
Why: only free option with a daily quota (500 RPD) large enough for 100-question runs. OpenRouter free (50/day) rejected. Groq has 100 RPD, so it is the backup only.
Caveat: Gemini free tier may use prompts to improve Google products. Only public data (PubMedQA) goes through it; never private documents.
Design: one client (src/medrag/llm.py) with on-disk cache, rate limiter and call counter; standard library only.
Note: the model ID is "gemini-3.5-flash-lite", not the dashboard display name; found via scripts/list_gemini_models.py.

## D006 Baseline = flat RAG over a POOLED corpus of all 100 abstracts, k=5
Corpus: every abstract section of the 100 questions = 325 chunks, each tagged with its pubid. Retrieval must find the right abstract among 100, so the baseline is a real retrieval test (not trivial). We also log "gold abstract retrieved" to separate retrieval errors from reasoning errors.
Embedder: sentence-transformers/all-MiniLM-L6-v2 on CPU. long_answer is never shown to the model (it holds the conclusion = answer leak).
Prompt v1 vs v2 (disclosed): PubMedQA context has no conclusion section. Prompt v1 told the model to answer "maybe" when the context did not settle the question; in a 5-question smoke test it answered maybe 5/5 (accuracy 0.2). Prompt v2 says to answer yes/no when evidence leans one way and maybe only if mixed. v2 was chosen after seeing those 5 outputs (they are questions 1-5 of the 100). Rule from now on: NO further prompt tuning on this 100-question set. Smoke-test files are kept as results/smoke_prompt_v1_5q.jsonl; they are not reported as results.

## D007 Tag tree: MeSH tags, paper's clustering, local summaries (departures from the paper)
Read BASE_PAPER.pdf Sec. 2.2-2.3 before designing. Paper: LLM tags each chunk-graph with predefined categories; agglomerative clustering (dynamic delta_t = top 20% most similar pairs; merge only if ALL member pairs exceed delta_t; max 12 layers); U-Retrieval = LLM query tags + greedy top-down argmax, then bottom-up refinement with one LLM call per layer (4-6 layers). So faithful U-Retrieval costs roughly 1 (query tags) + 1 (answer) + 4-6 (refinement) calls per query. Our "about 1 call per query" is true ONLY for our cheaper variant.
Ours (departures, all disclosed): unit = one abstract (paper: one chunk graph); tags = PubMedQA's expert MeSH terms with generic "check tags" removed (Humans, Male, ...), no LLM; merged tag-summary = most frequent member tags (paper: LLM-written); query embedded directly (paper: LLM query tags); bottom-up refinement NOT implemented (only top-down half of U-Retrieval).
Faithful pieces kept: group similarity = mean pairwise tag cosine; dynamic top-20% threshold; all-pairs merge rule; max 12 layers; greedy argmax descent (beam=1).
Result of the all-pairs rule on MeSH tags: stalls at 7 layers with 123 top nodes (no single root).
Pool: 100 eval abstracts + 1000 distractors from pqa_unlabeled (seed 42) = 1100 abstracts, 3685 chunks. Dev set: 200 questions from distractor abstracts (seed 7) used for ALL design choices; the 100 eval questions were not used for tuning (but see EXP-002 note: first looked at once before the dev set existed).
Frozen configs (chosen on dev): tree-faithful = beam 1, question vs tag-summary embedding; tree-tuned = question vs node content-centroid, beam 10. Stop descent at nodes with <= 10 abstracts, then rank their chunks, k=5.
Rejected after dev testing: average linkage (worse recall), query-tag lookup variants (no better than summary at beam 1).

## D008 C4 checker design
NLI model = cross-encoder/nli-deberta-v3-small (Apache-2.0). Alternatives checked: MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli (MIT, backup); pritamdeka/PubMedBERT-MNLI-MedNLI REJECTED (no licence stated; trained on MedNLI, which is gated PhysioNet data).
Premise = sentence windows (1-2 sentences) of the cited passage, NOT the whole passage: the whole passage made verbatim copies score ~0 because NLI models are trained on short premises (diagnosed on a 10-question trial, unit-tested). Threshold 0.5 fixed in advance.
Validation: random-passage control, same-question wrong-passage control, and (pending) human labels on ~40 blind pairs.

## D009 Licences of the models we depend on (verified from Hugging Face pages)
sentence-transformers/all-MiniLM-L6-v2: Apache-2.0 (22.7M params, truncates at 256 word pieces). cross-encoder/nli-deberta-v3-small: Apache-2.0. Our own code: MIT (LICENSE). PubMedQA: MIT per metadata/GitHub page (dataset card licence section not verified, see D004).

## D010 Scope reduced to three contributions: C2 dropped
Decision (student delegated the choice, asking to drop the most complex, slowest, resource-hungry part): drop C2 (own-docs / PubMed-text / MeSH knowledge tiers).
Why: it is the largest and least started piece; every data source needs its own licence check (PubMed full text is licensed per article; MeSH is a large download with its own terms); it adds data plumbing, not a testable research claim; and the C1/C3/C4 story ("faithful tag-tree retrieval, cheap and checkable, using only free resources") stands without it.
Kept: MeSH terms as free tags inside the C1 tree (already built); free LLM tier, PubMedQA and local models are the "free resources".
Effect on progress: weights re-based without C2 (about 52/85, roughly 60% by the author's rough estimate; the work done did not change, only the denominator).
Rejected alternatives: dropping C4 (cheap, mostly built, and it is the "checkable" half of the pitch); dropping C3 (it is the evidence for everything else).

## D011 Checker: adopt the splitter fix, keep 2-sentence windows as default
**Decision:** the fixed sentence splitter is the default. Window span stays 2; span 3 is reported as a sensitivity row.
**Why:** the splitter changes were bugs with unit tests, so no tuning is involved. Span 3 is a tuning choice with thin
evidence (3 repaired pairs across both label sets, 0 broken), and keeping span 2 keeps EXP-004..006 comparable.
**Rejected:** (1) adopting span 3 now: wait for human labels and subtle-distortion pairs. (2) tuning the 0.5 threshold:
it was fixed in advance and stays fixed. (3) re-scoring the first 40 pairs as validation of the fixes: they motivated
the fixes, so a fresh set was drawn instead.

## D012 One `ask()` entry point, a cache-only guard, and a saved embedding matrix
**Decision:** add `src/medrag/pipeline.py` with `MedRAG.ask(question)` / `ask()`: retrieve (flat or tag tree), one cited-answer
LLM call, then the local citation check, returned as one plain dictionary. `scripts/ask.py` is a thin command-line wrapper.
Two supporting choices: (1) `LLM.cache_only` makes a cache miss raise `CacheMiss` instead of calling the API, so a command can
promise zero calls; (2) the chunk embedding matrix is saved under `data/cache/`, keyed by a hash of the chunk ids and the
embedding model, so start-up takes seconds instead of re-embedding all 3,685 chunks (about 2 minutes) every time.
**Why:** until now the parts were joined only inside evaluation scripts. A single entry point makes the project usable and
demonstrable, gives a demo page or tests one thing to call, and re-uses the already-tested pieces without changing them.
**Rejected:** (a) a web server or REST API: nothing needs one, and a hosted LLM endpoint would expose the free-tier key and
quota; (b) re-implementing retrieval or the checker inside `ask()`: it would let the demo drift from what was evaluated;
(c) making `--cache-only` the default: a new user would get nothing for a new question.
**Limits:** answers come from the 1,100-abstract pool, so questions outside that topic range find weak evidence; the cache
lives in `data/cache/` (not in the repository), so a fresh clone must make one real call per new question.

## D013 Website: a static replay site on GitHub Pages, with a host-agnostic backend for a live demo
**Context:** the project is to be a public website. A live backend needs about 2 GB of RAM (measured: about 1.2 GB steady,
1.4 GB peak with the citation check; see HOSTING_LIMITS.md). Free tiers read from the providers' own pages: Render and
Railway have 512 MB, Fly.io needs a card and costs more than its allowance for 2 GB, PythonAnywhere has 512 MB of disk
and an outbound allowlist, Hugging Face Spaces needs a paid PRO plan for Docker or Gradio Spaces, Koyeb was not readable,
Cloud Run fits but needs a billing account with a card. GitHub Pages is free but static only.
**Decision:** (1) the public site is a static replay of the logged results, hosted on GitHub Pages, built from an export
of cache-only `ask()` answers (no API calls, no key, no quota); (2) the backend is written as a small, host-agnostic
service so the same code can run locally for the viva or on a paid or card-backed host later without a rewrite; (3) the
page says plainly that it replays logged results and shows the real accuracy numbers.
**Rejected:** a free live backend (no confirmed host); Cloud Run now (needs a card, and the budget is zero); dropping the
citation check to fit a smaller host (still above 512 MB, and the check is the project's "checkable" claim); a
bring-your-own-key browser app (key handling and retrieval in the browser are too much work for the time left).
**Reconsider if:** a host is found that fits for free, or the student chooses to add a payment method to Cloud Run.

## D014 A second question set for replication, selected by an environment variable
**Context:** repeated runs on the same 100 questions cannot narrow a gap's interval; more questions can. **Decision:** add
"set B" (100 new labelled questions, seed 43, same 1,000 distractors) in `data/set_b/`, selected by `MEDRAG_DATA_DIR`
(pool, questions and tree all follow it) with results in a separate folder via `MEDRAG_RESULTS_DIR`. Defaults are
unchanged, so every set-A script behaves exactly as before and the set-A tables cannot be contaminated. Method settings
stay frozen from the set-A dev set; nothing is tuned on set B. **Rejected:** enlarging the existing pool with more
questions (would change set A's setup and invalidate earlier numbers); copying the scripts for set B (duplicate code).
