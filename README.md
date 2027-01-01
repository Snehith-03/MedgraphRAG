# MedgraphRAG-lite: faithful tag-tree retrieval, cheap and checkable, using only free resources

A small, honest re-implementation of the ideas in **MedGraphRAG** (Wu et al., *Medical Graph RAG*,
[arXiv:2408.04187](https://arxiv.org/abs/2408.04187)) built as a final-year B.Tech major project.
It needs no paid API, no database server and no Docker. It runs on a laptop with a free Gemini API key.

**Status: work in progress** (roughly 65% done; the scope is three contributions: C1, C3, C4). Numbers below are real outputs from the logs in
[`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md); the limitations are listed just as plainly.

## What is new here and what is reused
- **Reused ideas (from the paper):** a tag hierarchy over documents, and a top-down search over it. All code here is newly written; none was copied from the paper's repository.
- **Not new:** checking citations with an NLI model is an established technique; it is used here, not invented here.
- **This project's own contribution:** (1) a tag tree that needs no LLM, no paid model and no graph database; (2) an honest comparison including a negative result (the paper-style greedy search fails on free MeSH tags, a tuned search recovers it); (3) cost accounting against a per-summary LLM scan; (4) a citation checker tested against controls and labelled pairs.
- **Not a claim:** this does not beat the paper or the public repository. The dataset, model, tags and scale all differ, so the numbers are not comparable with the paper's.

## Why this project exists
The paper proposes a tag hierarchy and a "U-Retrieval" search over it. The public code
([ImprintLab/Medical-Graph-RAG](https://github.com/ImprintLab/Medical-Graph-RAG), MIT) does not contain a tag
hierarchy in the files I audited ([`docs/REPO_AUDIT.md`](docs/REPO_AUDIT.md)). Its retrieval makes **one LLM call per stored
summary**, about `Q + N + 2` calls per query, and it needs GPT-4, Neo4j and MIMIC/UMLS data. This project asks:
can the tag-tree idea be rebuilt cheaply, with embeddings instead of an LLM scan, and can its answers be checked automatically?

| Contribution | What it is | State |
|---|---|---|
| **C1** tag-tree retrieval | MeSH tags, paper-style agglomerative clustering, top-down search by embeddings | Built and evaluated. Bottom-up refinement and LLM query tags **not** implemented. |
| ~~C2~~ free knowledge tiers | Own docs, open PubMed text, MeSH tiers | **Dropped** (decision D010): MeSH is used only as the tree's free tags |
| **C3** evaluation harness | Accuracy, LLM calls per query, latency; flat RAG vs tag tree vs an LLM scan | Flat and tag tree compared; run-to-run noise measured; the scan's per-query cost measured on a tiny pool (our reimplementation) and extrapolated |
| **C4** citation-support check | Cited answers plus a local NLI checker | Built and run on flat and tag tree; checked against 40 pairs labelled by a human (and 23 more by Claude). One labeller, so a first check, not a benchmark. |

## Results so far (PubMedQA, 100 held-out questions, pool of 1,100 abstracts)
Same LLM (`gemini-3.5-flash-lite`), prompt and k=5 for every method; only retrieval differs. One run per row (flat RAG was repeated three times, see below).

| Method | Accuracy | Right abstract retrieved | Comparisons / query | LLM calls / query |
|---|---|---|---|---|
| Flat embedding RAG | 0.64 (repeats: 0.61, 0.61) | 0.99 | 3,685 | 1 |
| Tag tree, paper-style greedy search | 0.37 | 0.36 | 146 | 1 |
| Tag tree, tuned (content centroid, beam 10) | 0.58, 0.58, 0.55 (mean 0.57); set B: 0.67 | 0.97 | 504 | 1 |
| Repo-style LLM scan (our reimplementation, tiny pool) | not compared | 5/5 on 5 queries | n/a | **N**: 20 measured at N = 20; about 1,100 extrapolated for this pool |

![Accuracy of every run](results/fig_accuracy.png)

![Cost per query](results/fig_cost.png)

Always answering "yes" scores 0.53. Full table with intervals and paired tests: [
esults/summary_table.md](results/summary_table.md). **How to read this:**
- The tuned tree is **not distinguishable from flat RAG**. On the first 100 questions (set A) flat led by 5 points over three runs each (interval -0.003 to +0.107, EXP-013), but on 100 new questions (set B, frozen settings, EXP-014) the tree was 2 points ahead (0.67 vs 0.65). Over all 200 questions the gap is 1.5 points in flat's favour (interval -0.018 to +0.048): at most a few points either way. The paper-style greedy tree is clearly **worse** (p < 0.001).
- The tree needs about 7x fewer similarity comparisons than flat search, but those are cheap local dot products, so this is not a speed claim. Its real argument is against an LLM-per-summary scan.
- The accuracy ceiling (about 0.65 even when the right abstract is retrieved) comes from PubMedQA contexts that omit the conclusion, not from retrieval.
- **Noise, measured:** the identical flat setup run three times scored 0.64, 0.61 and 0.61. Retrieval never varies, but about 12% of individual answers change between runs. So treat accuracy gaps under about 3 to 6 points as unproven, and n = 100.
- **LLM-scan cost:** the scan check is our own reimplementation (the repo's code needs Neo4j and GPT-4). It made exactly N rating calls per query, about 85 s per query on the free tier. The 1,100-call figure is arithmetic from that measurement, not a measured run.

**Citation check (C4, 100 answers per retriever, about 144 cited sentences each):** with the fixed sentence splitter, 96% of cited
sentences were judged supported by their cited passage for both flat RAG (137/142) and the tuned tree (138/144); the two retrievers
are indistinguishable here. A random passage was judged supporting 0 of 142 and 1 of 144 times, and a wrong passage from the same
question 3 of 142 and 2 of 144 times. So the checker separates right from wrong source.
**Human check:** one person labelled 40 stratified pairs (hard cases over-sampled, so this is not an accuracy figure). The checker agreed with them on 32/40 as first entered (kappa 0.55) and on 34/40 after they reviewed their disagreements (kappa 0.65). Its errors are mostly false alarms, rejecting evidence the human accepts, which is the safe direction. On 23 further fresh pairs labelled only by Claude it agreed on 22. The splitter fix came from these same 40 pairs, so that gain is not independent evidence. The model mostly copies sentences, which is easy to support, and the checker's ability to catch subtle distortions (a dropped qualifier) is unmeasured.

## Limitations (read these first)
- Tags come from PubMedQA's MeSH terms, not from an LLM as in the paper; summaries are the most frequent tags, not LLM-written. See decision D007 in [`docs/DECISIONS.md`](docs/DECISIONS.md).
- Faithful U-Retrieval costs roughly 1 + 1 + 4 to 6 LLM calls per query. Ours uses 1, because it skips the bottom-up refinement.
- The tuned tree variant compares questions with content centroids (a departure from tag-only matching), chosen on a separate dev set.
- The NLI checker is a general-domain model (SNLI/MNLI), not a medical one.
- Only one LLM (Gemini Flash-Lite) and one dataset (PubMedQA) were used; the tag-tree runs were not repeated, so their 6-point gap to flat RAG is within what noise and n = 100 can produce.
- The LLM-scan row is a reimplementation of the repo's idea on a 20-abstract pool, not the repo's own run.
- The free Gemini tier is rate limited (15 requests/minute, 500/day for this model as shown in my dashboard) and may use prompts to improve Google products, so only public data is sent.

## Repository layout
```
src/medrag/   llm.py (cached, rate-limited client)  data.py  embed.py  baseline.py (flat RAG)
              tagtree.py (tree build + search)  treerag.py  cited.py  support.py (citation checker)
              llmscan.py (repo-style LLM scan, for the cost check)  pipeline.py (ask(): retrieve + cited answer + check)
scripts/      load_pubmedqa.py  build_pool.py  build_dev.py  build_tree.py  eval_retrieval.py
              run_method.py  analyze_runs.py  analyze_noise.py  run_cited.py  check_saved.py  run_llm_scan.py
              make_label_sheet.py  make_fresh_sheet.py  score_labels.py  compare_checker_configs.py  compare_label_sets.py
              make_results_table.py  make_figures.py  ask.py (command-line question answering)
              distortion_test.py  measure_ram.py  export_replay.py (data for the website)
              build_set_b.py  analyze_set_b.py (second question set for replication)
site/         the static replay website (index.html, style.css, app.js, replay.js generated by export_replay.py)
tests/        unit tests on synthetic data (no model, key or network needed)
docs/         DECISIONS (every design choice), EXPERIMENTS (every run), API_LIMITS, HOSTING_LIMITS, REPO_AUDIT, REPORT_OUTLINE
results/      per-question logs (ids and labels only; no abstract text). Cited-answer files hold abstract text, so they are git-ignored.
```

## Reproduce (Windows PowerShell, Python 3.12)
```powershell
python -m venv .venv ; . .\scripts\env.ps1        # keeps pip/Hugging Face caches inside the project folder
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
copy .env.example .env                              # then add your own free Gemini key and model id (see docs/API_LIMITS.md)
python scripts/load_pubmedqa.py                     # downloads PubMedQA, samples 100 questions (seed 42)
python scripts/build_pool.py 1000 ; python scripts/build_dev.py ; python scripts/build_tree.py
python scripts/eval_retrieval.py dev                # free: no LLM calls
python scripts/run_method.py flat                   # 100 LLM calls; also: tree-faithful, tree-tuned
python scripts/run_cited.py flat                    # cited answers, 100 LLM calls; saved locally (contains abstract text)
python scripts/check_saved.py results/cited_flat.jsonl   # citation check: local, 0 LLM calls (--span 3 for wider windows)
python scripts/run_llm_scan.py 5 20                 # LLM-scan cost check: 100 LLM calls
python scripts/build_set_b.py                     # second question set (replication), zero LLM calls
$env:MEDRAG_DATA_DIR="data/set_b"; $env:MEDRAG_RESULTS_DIR="results/set_b"
python scripts/build_tree.py ; python scripts/run_method.py flat --fresh ; python scripts/run_method.py tree-tuned --fresh   # 200 LLM calls
Remove-Item Env:MEDRAG_DATA_DIR, Env:MEDRAG_RESULTS_DIR ; python scripts/analyze_set_b.py      # set B alone and A+B together, zero LLM calls
python -m unittest discover tests                   # set PYTHONPATH=src first
```
Data is **not** included in this repository; the scripts download it.

## Try it
Ask one question and see the answer, the cited evidence sentences, and whether each is supported by its cited passage:
```powershell
python scripts/ask.py --eval 3 --cache-only        # evaluation question 3; guarantees ZERO API calls (needs its answer cached)
python scripts/ask.py "your biomedical yes/no question"   # costs ONE free-tier LLM call, then it is cached
python scripts/ask.py --eval 3 --method flat --passages    # flat | tree-tuned (default) | tree-faithful
```
or from Python: `from medrag.pipeline import ask; r = ask("...")`, which returns the decision, evidence (with supported flags),
retrieved passages with PubMed links, and cost statistics. The answer cache is local, so a fresh clone has nothing cached:
`--cache-only` works only after a question has been answered once. Answers come from the 1,100-abstract pool, so questions far
from those topics find weak evidence.

## Website (static replay)
`site/` is a static page that replays the logged results: for each of the 100 evaluation questions it shows the answer of flat RAG
and of the tuned tag tree side by side, each cited sentence marked supported or not, the PubMed links of the retrieved passages, and
the tag-tree path. It runs no model and needs no key. It does **not** show the evidence-sentence text, because that is copied from
PubMed abstracts. A live backend was not built for the public site: the full app needs about 1.2 GB of RAM (measured, see
`docs/HOSTING_LIMITS.md`) and no free host that fits was found (decision D013).
```powershell
python scripts/export_replay.py          # rebuild site/replay.js from cached answers, ZERO API calls
python -m http.server 8000 --directory site    # then open http://localhost:8000
```
`.github/workflows/pages.yml` publishes `site/` to GitHub Pages once Pages is switched on for the repository.

## Data, licences and credits
- Code in this repository: MIT, see [LICENSE](LICENSE). Data and models keep their own terms.
- **PubMedQA** (Jin et al., EMNLP-IJCNLP 2019): Hugging Face `qiaojin/PubMedQA`, MIT per its metadata and GitHub page. The abstracts are PubMed text and are not redistributed here.
- **MedGraphRAG** paper and repository: Wu et al., 2024 (repository MIT). This project reuses ideas, not code.
- NLI model `cross-encoder/nli-deberta-v3-small` (Apache-2.0); embeddings `sentence-transformers/all-MiniLM-L6-v2` (Apache-2.0, 22.7M parameters, inputs truncated at 256 word pieces).
- Not for clinical use. It is a research prototype and its answers must not be used for medical decisions.
