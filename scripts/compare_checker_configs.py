"""Score three checker settings against labels on the FRESH sheet (never used to design the fixes).
  python scripts/compare_checker_configs.py data/labels/sheet2_claude.csv
Settings: old (legacy splitter, span 2) | fixed splitter, span 2 | fixed splitter, span 3.
Threshold is fixed at 0.5 for all (chosen in advance, not tuned).
"""
import csv
import json
import re
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, "src")
from medrag.support import SupportChecker, windows

LEGACY_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")


def legacy_windows(passage: str) -> list[str]:
    s = [p for p in LEGACY_SPLIT.split(passage.strip()) if p] or [passage]
    return s + [a + " " + b for a, b in zip(s, s[1:])]


path = sys.argv[1]
keyfile = sys.argv[2] if len(sys.argv) > 2 else "data/labels/key2.json"  # key.json for the original 40 pairs
key = {k["id"]: k for k in json.load(open(keyfile))}
rows = [r for r in csv.DictReader(open(path, encoding="utf-8-sig")) if r["label"].strip() in ("0", "1")]
if rows and "passage" not in rows[0]:  # a labels-only file (id,label): take claim + passage text from the blank sheet
    text = {r["id"]: r for r in csv.DictReader(open(path.replace("_claude", ""), encoding="utf-8-sig"))}
    rows = [{**text[r["id"]], "label": r["label"]} for r in rows]
print(f"labels from: {path} | labelled pairs: {len(rows)}")
checker = SupportChecker()
configs = {"old (legacy split, span 2)": legacy_windows,
           "fixed split, span 2": lambda p: windows(p, 2),
           "fixed split, span 3": lambda p: windows(p, 3)}
for name, fn in configs.items():
    conf, by_type, wrong_cases = Counter(), Counter(), []
    for r in rows:
        cands = [w for p in r["passage"].split("\n---\n") for w in fn(p)]
        pe = float(np.max(checker.entail_prob(cands, [r["claim"]] * len(cands))))
        pred, lab, t = int(pe >= 0.5), int(r["label"]), key[int(r["id"])]["type"]
        conf[(lab, pred)] += 1
        by_type[(t, lab == pred)] += 1
        if lab != pred:
            wrong_cases.append((r["id"], t, lab, round(pe, 2)))
    tp, tn, fp, fn = conf[(1, 1)], conf[(0, 0)], conf[(0, 1)], conf[(1, 0)]
    n = len(rows)
    po = (tp + tn) / n
    pe_ = ((tp + fn) * (tp + fp) + (fp + tn) * (fn + tn)) / n ** 2
    kappa = (po - pe_) / (1 - pe_) if pe_ < 1 else float("nan")
    print(f"\n== {name}\n  agree {tp + tn}/{n} = {po:.2f} | kappa {kappa:.2f} | too lenient (label 0, checker 1): {fp}"
          f" | too strict (label 1, checker 0): {fn}")
    for t in ("real", "wrong", "unc"):
        a, b = by_type[(t, True)], by_type[(t, False)]
        if a + b:
            print(f"  {t:6}: agreement {a}/{a + b}")
    print("  disagreements (id, type, label, checker p):", wrong_cases)
