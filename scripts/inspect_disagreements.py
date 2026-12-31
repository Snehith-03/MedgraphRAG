"""Show where the checker and a label file disagree (run only AFTER labelling is finished).
  python scripts/inspect_disagreements.py data/labels/sheet_claude.csv
"""
import csv
import json
import sys

key = {k["id"]: k for k in json.load(open("data/labels/key.json"))}
sheet = {r["id"]: r for r in csv.DictReader(open("data/labels/sheet.csv", encoding="utf-8-sig"))}
lab = {r["id"]: int(r["label"]) for r in csv.DictReader(open(sys.argv[1], encoding="utf-8-sig"))}
for i, k in key.items():
    i = str(i)
    if lab[i] != k["checker"]:
        r = sheet[i]
        kind = "checker too STRICT" if lab[i] == 1 else "checker too LENIENT"
        print(f"id {i} [{k['type']}] {kind} | p_entail={k['checker_p']:.2f} | label={lab[i]}")
        print(f"  CLAIM:   {r['claim']}\n  PASSAGE: {r['passage'][:420]}\n")
