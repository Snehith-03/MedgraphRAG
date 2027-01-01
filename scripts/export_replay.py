"""Export logged answers for the public replay website. Makes ZERO LLM calls (cache-only).

  python scripts/export_replay.py                 # writes site/replay.js
  python scripts/export_replay.py --with-text     # ALSO include the model's evidence sentences (see below)

For each of the 100 evaluation questions and each retrieval method whose answers are cached, run ask() in cache-only
mode (retrieval + cached answer + local NLI citation check) and keep only what the page shows: the decision, the gold
label, whether each cited sentence is supported (with its entailment score), which PubMed abstracts were retrieved
(as links), and the tag-tree path.

By default NO abstract text and NO evidence-sentence text is written, because the evidence sentences are near-verbatim
excerpts of PubMed abstracts and this project does not redistribute abstract text (decision D013). --with-text is for
local viewing only; do not commit a file made with it.

A method that does not have ALL 100 answers cached (the paper-style tree was never run with the cited prompt, only a
few smoke-test questions) is skipped, and the page simply does not offer it. Nothing is invented to fill the gap.
"""
import argparse
import json
import sys
from collections import Counter

sys.path.insert(0, "src")
sys.stdout.reconfigure(encoding="utf-8")

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--with-text", action="store_true", help="include evidence-sentence text (local use only, do not commit)")
ap.add_argument("--out", default="site/replay.js")
args = ap.parse_args()

from medrag.data import load_questions  # noqa: E402
from medrag.llm import CacheMiss  # noqa: E402
from medrag.pipeline import METHODS, MedRAG  # noqa: E402

questions = load_questions()
gold_counts = Counter(q["final_decision"] for q in questions)
majority = max(gold_counts.values()) / len(questions)

NAMES = {"flat": "Flat RAG (baseline)",
         "tree-tuned": "Tag tree (tuned)",
         "tree-faithful": "Tag tree (paper-style greedy)"}
WHAT = {"flat": "Search every chunk of every abstract by embedding similarity.",
        "tree-tuned": "Search down the MeSH-tag tree comparing the question with each node's content, keeping 10 branches.",
        "tree-faithful": "Search down the tag tree greedily on tag summaries, as the paper describes."}

shared_checker = None
methods_out, results = [], {}
for method in METHODS:
    print(f"== {method}", file=sys.stderr)
    rag = MedRAG.build(method, cache_only=True)
    rag.checker = shared_checker
    rows, missing = [], 0
    for i, q in enumerate(questions):
        try:
            r = rag.ask(q["question"], check=True)
        except CacheMiss:
            missing += 1
            continue
        shared_checker = rag.checker or shared_checker
        item = {
            "i": i, "decision": r["decision"], "all_supported": r["all_supported"],
            "evidence": [{"supported": e["supported"], "p": None if e["p_entail"] is None else round(e["p_entail"], 2),
                          "cites": e["cites"], "valid": e["citations_valid"],
                          **({"text": e["text"]} if args.with_text else {})} for e in r["evidence"]],
            "retrieved": [{"n": p["n"], "pubid": p["pubid"], "url": p["url"], "source": str(p["pubid"]) == str(q["pubid"])}
                          for p in r["passages"]],
            "source_retrieved": any(str(p["pubid"]) == str(q["pubid"]) for p in r["passages"]),
            "comparisons": r["stats"]["comparisons"],
            # every logged answer came from exactly ONE LLM call; stats["llm_calls"] is 0 here only because the
            # answer is served from the cache, which would make the page say "0 LLM calls"
            "llm_calls": 1,
        }
        tree = r["stats"]["tree"]
        if tree.get("n_nodes"):
            tags = (tree.get("node_summaries") or [""])[0]
            item["tree"] = {"nodes": tree["n_nodes"], "abstracts": tree["n_candidate_abstracts"],
                            "tags": tags if len(tags) <= 110 else tags[:107] + "..."}
        rows.append(item)
        if len(rows) % 25 == 0:
            print(f"   {len(rows)} done", file=sys.stderr)
    if missing:
        print(f"   {method}: {missing} of {len(questions)} answers are not cached", file=sys.stderr)
    if missing:
        # never publish a partial set: the page would compare methods on different questions
        print(f"   {method}: skipped ({len(questions) - missing} of {len(questions)} cached cited answers)", file=sys.stderr)
        continue
    gold = {q_i: questions[q_i]["final_decision"] for q_i in range(len(questions))}
    n = len(rows)
    correct = sum(r["decision"] == gold[r["i"]] for r in rows)
    # same definition as the experiment logs (EXP-008): only sentences whose citations point at real retrieved passages
    sents = [e for r in rows for e in r["evidence"] if e["valid"] and e["supported"] is not None]
    methods_out.append({"id": method, "name": NAMES[method], "what": WHAT[method], "n": n,
                        "accuracy": round(correct / n, 3), "correct": correct,
                        "sentences": len(sents), "supported": sum(e["supported"] for e in sents),
                        "all_supported_answers": sum(1 for r in rows if r["all_supported"]),
                        "source_retrieved": sum(r["source_retrieved"] for r in rows),
                        "comparisons": round(sum(r["comparisons"] for r in rows) / n)})
    results[method] = rows

if not results:
    sys.exit("no method had cached answers: nothing to export")

data = {"majority": round(majority, 3), "gold_counts": dict(gold_counts), "with_text": args.with_text,
        "questions": [{"i": i, "question": q["question"], "gold": q["final_decision"], "pubid": q["pubid"],
                       "url": f"https://pubmed.ncbi.nlm.nih.gov/{q['pubid']}/"} for i, q in enumerate(questions)],
        "methods": methods_out, "results": results}

import pathlib  # noqa: E402
out = pathlib.Path(args.out)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text("// Generated by scripts/export_replay.py from logged, cached answers. Do not edit by hand.\n"
               "window.REPLAY = " + json.dumps(data, ensure_ascii=True, separators=(",", ":")) + ";\n", encoding="utf-8", newline="\n")
print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KB); methods: {[m['id'] for m in methods_out]}; with_text={args.with_text}")
for m in methods_out:
    print(f"  {m['name']}: accuracy {m['correct']}/{m['n']}, supported {m['supported']}/{m['sentences']}, "
          f"source abstract retrieved {m['source_retrieved']}/{m['n']}")
