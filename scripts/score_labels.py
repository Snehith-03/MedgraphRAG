"""Score the checker against YOUR labels.  python scripts/score_labels.py
Reads data/labels/sheet.csv (filled 'label' column: 1 supports / 0 does not) and data/labels/key.json.
"""
import csv
import json
from collections import Counter

import sys

path = sys.argv[1] if len(sys.argv) > 1 else "data/labels/sheet.csv"  # e.g. data/labels/sheet_claude.csv
key = {k["id"]: k for k in json.load(open("data/labels/key.json"))}
rows = [r for r in csv.DictReader(open(path, encoding="utf-8-sig")) if r["label"].strip() in ("0", "1")]
print(f"labels from: {path}\nlabelled pairs: {len(rows)}")
if not rows:
    raise SystemExit("no labels found: fill the 'label' column with 1 or 0")
conf = Counter((int(r["label"]), key[int(r["id"])]["checker"]) for r in rows)
tp, tn, fp, fn = conf[(1, 1)], conf[(0, 0)], conf[(0, 1)], conf[(1, 0)]
n = len(rows)
po = (tp + tn) / n
pe = ((tp + fn) * (tp + fp) + (fp + tn) * (fn + tn)) / n ** 2
print(f"label=1 & checker=1 (agree, supported):   {tp}\nlabel=0 & checker=0 (agree, unsupported): {tn}")
print(f"label=0 & checker=1 (checker too lenient): {fp}\nlabel=1 & checker=0 (checker too strict):  {fn}")
print(f"agreement {po:.2f} | Cohen's kappa {(po - pe) / (1 - pe) if pe < 1 else float('nan'):.2f} | "
      f"precision(supported) {tp / (tp + fp) if tp + fp else float('nan'):.2f} | recall(supported) {tp / (tp + fn) if tp + fn else float('nan'):.2f}")
for t in ("real", "wrong", "unc"):
    sub = [r for r in rows if key[int(r["id"])]["type"] == t]
    if sub:
        a = sum(int(r["label"]) == key[int(r["id"])]["checker"] for r in sub)
        print(f"  {t:6}: agreement {a}/{len(sub)}")
