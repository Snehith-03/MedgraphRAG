"""C4 step 2: check citation support on saved cited answers. Local only: 0 LLM calls, re-runnable.
  python scripts/check_saved.py results/cited_flat.jsonl [--premise window|passage] [--threshold 0.5] [--show N]
Reports: citation coverage/validity, SUPPORTED rate, and the NEGATIVE CONTROL (same sentence vs a random
passage from another question; a useful checker rates almost none of those as supported).
"""
import json
import random
import sys

import numpy as np

sys.path.insert(0, "src")
from medrag.support import SupportChecker, check_evidence

path = sys.argv[1]
arg = lambda name, default: sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default
premise, thr, show = arg("--premise", "window"), float(arg("--threshold", 0.5)), int(arg("--show", 0))
span = int(arg("--span", 2))  # sentences per window: 2 = EXP-004..006 setting, 3 = tested in EXP-008

rows = [json.loads(l) for l in open(path, encoding="utf-8")]
checker = SupportChecker()
for r in rows:
    r["checks"] = check_evidence(checker, r["evidence"], r["passages"], thr, premise, span)

rng = random.Random(0)
ctrl = []
for idx, r in enumerate(rows):
    others = [p for j, o in enumerate(rows) if j != idx for p in o["passages"]]
    for c in r["checks"]:
        if c["citations_valid"]:
            res = check_evidence(checker, [{"text": c["text"], "cites": [1]}], [rng.choice(others)], thr, premise, span)
            ctrl.append(res[0]["p_entail"])

# hard control: the same claim, but cite a DIFFERENT passage from the SAME question's retrieval (wrong source, same topic)
hard = []
for r in rows:
    for c in r["checks"]:
        wrong = [i for i in range(1, len(r["passages"]) + 1) if i not in c["cites"]]
        if c["citations_valid"] and wrong:
            res = check_evidence(checker, [{"text": c["text"], "cites": [rng.choice(wrong)]}], r["passages"], thr, premise, span)
            hard.append(res[0]["p_entail"])

n = len(rows)
sent =[c for r in rows for c in r["checks"]]
valid = [c for c in sent if c["citations_valid"]]
print(f"{path} | premise={premise} | span={span} | threshold={thr} | NLI={checker.model.config._name_or_path}")
print(f"answers {n} | evidence sentences {len(sent)} | with citation {sum(c['has_citation'] for c in sent)} | all citations valid {len(valid)}")
if valid:
    print(f"SUPPORTED:         {sum(c['supported'] for c in valid)}/{len(valid)} = {np.mean([c['supported'] for c in valid]):.2f}"
          f"  (mean p_entail {np.mean([c['p_entail'] for c in valid]):.2f})")
if ctrl:
    print(f"NEGATIVE CONTROL:  {sum(p >= thr for p in ctrl)}/{len(ctrl)} = {np.mean([p >= thr for p in ctrl]):.2f} judged supported"
          f"  (mean p_entail {np.mean(ctrl):.2f})  <- should be near 0")
if hard:
    print(f"HARD CONTROL:      {sum(p >= thr for p in hard)}/{len(hard)} = {np.mean([p >= thr for p in hard]):.2f} judged supported"
          f"  (wrong passage, same question; mean p_entail {np.mean(hard):.2f})  <- should be low")
for r in rows:
    r["all_supported"] = bool(r["checks"]) and all(c["supported"] for c in r["checks"])
print(f"answers whose EVERY evidence sentence is supported: {sum(r['all_supported'] for r in rows)}/{n}")
ok = [r for r in rows if r["all_supported"]]
if ok and len(ok) < n:
    bad = [r for r in rows if not r["all_supported"]]
    print(f"  decision accuracy | fully supported: {np.mean([r['correct'] for r in ok]):.2f} (n={len(ok)})"
          f"   | not fully supported: {np.mean([r['correct'] for r in bad]):.2f} (n={len(bad)})")
shown = 0
for r in rows:
    for c in r["checks"]:
        if shown < show and c["p_entail"] is not None:
            shown += 1
            print(f"\np={c['p_entail']:.2f} {'SUPPORTED' if c['supported'] else 'not supp.'} | CLAIM: {c['text']}\n   BEST PREMISE: {c['best_premise']}")
