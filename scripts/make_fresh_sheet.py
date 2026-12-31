"""Make a FRESH validation sheet (pairs not used in EXP-006) to test checker fixes honestly.
  python scripts/make_fresh_sheet.py [n_real] [n_wrong] [n_hard]
Writes data/labels/sheet2.csv (blank 'label') and data/labels/key2.json (pair types).

Why a separate script: EXP-006 found checker bugs using the first 40 pairs. Re-scoring a fixed checker on
those same 40 would be tuning on the validation set. So we draw NEW pairs. To avoid favouring the fixes,
pairs are selected using the OLD checker (legacy splitter, window span 2): 'hard' = the old checker said
'not supported' or was unsure. Both old and new settings are then scored on the same pairs.
"""
import csv
import json
import random
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "src")
from medrag.support import SupportChecker

LEGACY_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")  # the splitter used in EXP-004..006


def legacy_windows(passage: str) -> list[str]:
    s = [p for p in LEGACY_SPLIT.split(passage.strip()) if p] or [passage]
    return s + [a + " " + b for a, b in zip(s, s[1:])]


def best_p(checker, claim: str, passages: list[str]) -> float:
    cands = [w for p in passages for w in legacy_windows(p)]
    return float(np.max(checker.entail_prob(cands, [claim] * len(cands))))


n_real, n_wrong, n_hard = (int(a) for a in (sys.argv[1:4] + ["14", "8", "12"][len(sys.argv[1:4]):]))
used = {r["claim"] for r in csv.DictReader(open("data/labels/sheet.csv", encoding="utf-8-sig"))}
checker, rng = SupportChecker(), random.Random(2024)

seen, real, wrong, hard = set(used), [], [], []
for path in ("results/cited_flat.jsonl", "results/cited_tree-tuned.jsonl"):
    for qi, r in enumerate(json.loads(l) for l in open(path, encoding="utf-8")):
        for ev in r["evidence"]:
            cites = sorted({c for c in ev["cites"] if 1 <= c <= len(r["passages"])})
            if not cites or ev["text"] in seen or len(cites) != len(set(ev["cites"])):
                continue
            seen.add(ev["text"])
            cited = [r["passages"][c - 1] for c in cites]
            p = best_p(checker, ev["text"], cited)
            item = {"claim": ev["text"], "passage": "\n---\n".join(cited), "src": path, "q": qi}
            is_hard = p < 0.8  # old checker: unsure or "not supported"
            (hard if is_hard else real).append({**item, "type": "unc" if is_hard else "real", "old_p": p})
            others = [i for i in range(1, len(r["passages"]) + 1) if i not in cites]
            if others:
                w = rng.choice(others)
                wrong.append({"claim": ev["text"], "passage": r["passages"][w - 1], "src": path, "q": qi,
                              "type": "wrong", "old_p": best_p(checker, ev["text"], [r["passages"][w - 1]])})

pick = (rng.sample(real, min(n_real, len(real))) + rng.sample(wrong, min(n_wrong, len(wrong)))
        + rng.sample(hard, min(n_hard, len(hard))))
rng.shuffle(pick)
Path("data/labels").mkdir(parents=True, exist_ok=True)
with open("data/labels/sheet2.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f)
    w.writerow(["id", "claim", "passage", "label"])
    for i, p in enumerate(pick):
        w.writerow([i, p["claim"], p["passage"], ""])
json.dump([{"id": i, "type": p["type"], "old_p": p["old_p"]} for i, p in enumerate(pick)],
          open("data/labels/key2.json", "w"), indent=1)
print(f"wrote data/labels/sheet2.csv with {len(pick)} fresh pairs (real {min(n_real, len(real))}, "
      f"wrong {min(n_wrong, len(wrong))}, hard {min(n_hard, len(hard))}); available: real {len(real)}, "
      f"wrong {len(wrong)}, hard {len(hard)}")
