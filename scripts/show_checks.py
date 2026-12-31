"""Print evidence sentences with their NLI score and the cited passage, to eyeball checker behaviour.
Run: python scripts/show_checks.py results/cited_flat.jsonl [max_rows]
"""
import json
import sys

rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]
limit = int(sys.argv[2]) if len(sys.argv) > 2 else 99
shown = 0
for r in rows:
    for c in r["checks"]:
        if c["p_entail"] is None or shown >= limit:
            continue
        shown += 1
        cited = " || ".join(r["passages"][i - 1][:230] for i in sorted(set(c["cites"])))
        print(f"p={c['p_entail']:.2f} {'SUPPORTED' if c['supported'] else 'not supp.'} | CLAIM: {c['text']}\n      CITED: {cited}\n")
