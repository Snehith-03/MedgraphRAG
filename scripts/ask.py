"""Ask one question and see the answer, its cited evidence, and whether each cited sentence is supported.

  python scripts/ask.py "Does aspirin reduce the risk of colon cancer?"
  python scripts/ask.py --eval 3                      # use evaluation question #3 (0-99) and show its gold label
  python scripts/ask.py --eval 3 --cache-only         # guarantee ZERO API calls (works for questions answered before)
  python scripts/ask.py --eval 3 --method flat        # flat | tree-tuned (default) | tree-faithful
  python scripts/ask.py "..." --no-check --passages --json

A new question costs ONE real LLM call (free-tier quota). The answer is cached, so asking it again is free.
The pool is the 1,100 PubMed abstracts from the experiments, so questions outside that topic range will find
weak evidence; the system is a research prototype, not a medical tool.
"""
import argparse
import json
import sys
import textwrap

sys.path.insert(0, "src")
sys.stdout.reconfigure(encoding="utf-8")

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("question", nargs="?", help="the question to answer")
ap.add_argument("--eval", type=int, metavar="N", help="use evaluation question N (0-99) instead of typing one")
ap.add_argument("--method", default="tree-tuned", choices=["flat", "tree-tuned", "tree-faithful"])
ap.add_argument("--no-check", action="store_true", help="skip the citation check (faster: the NLI model is not loaded)")
ap.add_argument("--passages", action="store_true", help="also print the retrieved passages")
ap.add_argument("--cache-only", action="store_true", help="never call the API; fail if the answer is not cached")
ap.add_argument("--json", action="store_true", help="print the raw result dictionary as JSON")
args = ap.parse_args()

gold = None
if args.eval is not None:
    from medrag.data import load_questions
    q = load_questions()[args.eval]
    args.question, gold = q["question"], q["final_decision"]
if not args.question:
    ap.error("give a question, or use --eval N")

from medrag.llm import CacheMiss
from medrag.pipeline import MedRAG

print(f"loading ({args.method}) ...", file=sys.stderr)
rag = MedRAG.build(args.method, cache_only=args.cache_only)
try:
    r = rag.ask(args.question, check=not args.no_check)
except CacheMiss:
    sys.exit("This exact question has not been answered before, and --cache-only forbids an API call.\n"
             "Run again without --cache-only to make ONE real LLM call.")

if args.json:
    print(json.dumps(r, ensure_ascii=False, indent=2))
    sys.exit(0)

wrap = lambda s, ind="   ": textwrap.fill(s, 100, initial_indent=ind, subsequent_indent=ind)
s = r["stats"]
print(f"\nQUESTION: {r['question']}")
print(f"METHOD:   {r['method']}  |  LLM calls: {s['llm_calls']}" + (" (answer was cached)" if s["cached"] else " (real call)") +
      f"  |  retrieval comparisons: {s['comparisons']:,}  |  {s['total_s']} s")
if s["tree"].get("n_nodes"):
    tags = (s["tree"].get("node_summaries") or [""])[0]
    print(f"TREE:     searched down to {s['tree']['n_nodes']} node(s) covering {s['tree']['n_candidate_abstracts']} abstracts")
    if tags:
        print(textwrap.fill("first node's tags: " + (tags if len(tags) <= 110 else tags[:107] + "..."), 100,
                            initial_indent="          ", subsequent_indent="          "))
print(f"\nANSWER:   {r['decision'].upper()}" + (f"   (gold label: {gold})" if gold else ""))
print("\nEVIDENCE:")
if not r["evidence"]:
    print("   (the model gave no parsable evidence sentence)")
for e in r["evidence"]:
    if e["supported"] is None:
        mark = "CHECK SKIPPED" if e["citations_valid"] else "BAD CITATION"
    else:
        mark = ("SUPPORTED" if e["supported"] else "NOT SUPPORTED") + f" (entailment {e['p_entail']:.2f})"
    cites = ", ".join(f"[{c}]" for c in e["cites"]) or "no citation"
    print(f" - {mark}  cites {cites}")
    print(wrap(e["text"], "     "))
if r["all_supported"] is not None:
    print("\nEvery evidence sentence is supported by its cited passage." if r["all_supported"]
          else "\nAt least one evidence sentence is NOT supported by its cited passage: treat the answer with caution.")
print("\nSOURCES:")
for p in r["passages"]:
    print(f" [{p['n']}] PubMed {p['pubid']}  {p['url']}")
    if args.passages:
        print(wrap(p["text"], "     "))
