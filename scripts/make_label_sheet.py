"""Make a blind human-labelling sheet to validate the citation-support checker.
  python scripts/make_label_sheet.py results/cited_flat.jsonl [n_real] [n_wrong] [n_uncertain]
Writes data/labels/sheet.csv  (YOU fill the 'label' column: 1 = the passage supports the claim, 0 = it does not)
and   data/labels/key.json    (checker verdicts; do NOT open it until you finish labelling).
Pair types, shuffled together so you cannot tell them apart:
  real      : claim + the passage the model actually cited
  wrong     : same claim + a different passage from the same question (should NOT be supported)
  unc       : real pairs the checker was unsure about (0.2 <= p_entail <= 0.8) OR judged NOT supported.
              These are rare but the most informative, so they are over-sampled on purpose.
"""
import csv
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, "src")
from medrag.support import SupportChecker, check_evidence

path = sys.argv[1]
n_real, n_wrong, n_unc = (int(a) for a in (sys.argv[2:5] + ["20", "10", "10"][len(sys.argv[2:5]):]))
rows = [json.loads(l) for l in open(path, encoding="utf-8")]
checker, rng = SupportChecker(), random.Random(123)

real, wrong, unc = [], [], []
for qi, r in enumerate(rows):
    for c in check_evidence(checker, r["evidence"], r["passages"]):
        if not c["citations_valid"]:
            continue
        cited = sorted(set(c["cites"]))
        passage = "\n---\n".join(r["passages"][i - 1] for i in cited)
        item = {"claim": c["text"], "passage": passage, "q": qi}
        hard_case = 0.2 <= c["p_entail"] <= 0.8 or not c["supported"]  # unsure, or the checker said "not supported"
        (unc if hard_case else real).append({**item, "type": "unc" if hard_case else "real",
                                             "checker_p": c["p_entail"], "checker": int(c["supported"])})
        others = [i for i in range(1, len(r["passages"]) + 1) if i not in cited]
        if others:
            w = rng.choice(others)
            res = check_evidence(checker, [{"text": c["text"], "cites": [w]}], r["passages"])[0]
            wrong.append({"claim": c["text"], "passage": r["passages"][w - 1], "q": qi, "type": "wrong",
                          "checker_p": res["p_entail"], "checker": int(res["supported"])})

pick = rng.sample(real, min(n_real, len(real))) + rng.sample(wrong, min(n_wrong, len(wrong))) + rng.sample(unc, min(n_unc, len(unc)))
rng.shuffle(pick)
Path("data/labels").mkdir(parents=True, exist_ok=True)
with open("data/labels/sheet.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f)
    w.writerow(["id", "claim", "passage", "label"])
    for i, p in enumerate(pick):
        w.writerow([i, p["claim"], p["passage"], ""])
json.dump([{"id": i, "type": p["type"], "checker": p["checker"], "checker_p": p["checker_p"]} for i, p in enumerate(pick)],
          open("data/labels/key.json", "w"), indent=1)
print(f"wrote data/labels/sheet.csv with {len(pick)} pairs (real {min(n_real, len(real))}, wrong {min(n_wrong, len(wrong))}, "
      f"uncertain {min(n_unc, len(unc))}); available: real {len(real)}, wrong {len(wrong)}, uncertain {len(unc)}")
