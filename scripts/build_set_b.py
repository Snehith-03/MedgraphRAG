"""Build "set B": a second, independent set of 100 PubMedQA questions to replicate the flat-vs-tree comparison.

Why: on the first 100 questions (set A) the tuned tag tree scored about 5 points below flat RAG, but the interval just
touched zero (EXP-013). Repeating runs on the SAME 100 questions cannot narrow that; only more questions can.

  python scripts/build_set_b.py                 # zero LLM calls
  set MEDRAG_DATA_DIR=data/set_b ; python scripts/build_tree.py      # local, zero LLM calls

Set B = 100 labelled questions never used before (sample seed 43 from the 900 labelled questions that are not in set A)
+ the SAME 1,000 distractor abstracts as set A's pool, so pool size and difficulty match (1,100 abstracts).
Nothing here touches set A's files. Output folder: data/set_b/  (git-ignored, like all data).
"""
import json
import random
from collections import Counter
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

SEED = 43
N = 100
OUT = Path("data/set_b")
OUT.mkdir(parents=True, exist_ok=True)

set_a = [json.loads(l) for l in open("data/processed/pubmedqa_100.jsonl", encoding="utf-8")]
a_ids = {q["pubid"] for q in set_a}
pool_a = [json.loads(l) for l in open("data/processed/pool.jsonl", encoding="utf-8")]
distractors = [p for p in pool_a if not p["is_eval"]]

df = pd.read_parquet(hf_hub_download("qiaojin/PubMedQA", "pqa_labeled/train-00000-of-00001.parquet", repo_type="dataset"))
rows = [r for r in df.to_dict("records") if int(r["pubid"]) not in a_ids and len(r["context"]["contexts"]) and len(r["context"]["meshes"])]
print(f"labelled questions: {len(df)} | not in set A and usable: {len(rows)}")
random.Random(SEED).shuffle(rows)
sample = rows[:N]

recs = []
for r in sample:
    ctx = r["context"]
    recs.append({"pubid": int(r["pubid"]), "question": r["question"], "contexts": [str(c) for c in ctx["contexts"]],
                 "meshes": [str(m) for m in ctx["meshes"]], "long_answer": r["long_answer"],
                 "final_decision": r["final_decision"]})
with (OUT / "pubmedqa_100.jsonl").open("w", encoding="utf-8") as f:
    for q in recs:
        f.write(json.dumps(q, ensure_ascii=False) + "\n")

pool_b = [{"pubid": q["pubid"], "contexts": q["contexts"], "meshes": q["meshes"], "is_eval": True} for q in recs] + distractors
with (OUT / "pool.jsonl").open("w", encoding="utf-8") as f:
    for p in pool_b:
        f.write(json.dumps(p, ensure_ascii=False) + "\n")

b_ids = {q["pubid"] for q in recs}
d_ids = {p["pubid"] for p in distractors}
assert not (b_ids & a_ids), "set B overlaps set A"
assert not (b_ids & d_ids), "a set-B abstract is also a distractor"
assert len(pool_b) == len({p["pubid"] for p in pool_b}), "duplicate abstracts in pool B"
labels = Counter(q["final_decision"] for q in recs)
print(f"set B: {len(recs)} questions | labels {dict(labels)} | always-majority = {max(labels.values()) / len(recs):.2f}")
print(f"pool B: {len(pool_b)} abstracts ({len(recs)} eval + {len(distractors)} distractors, same distractors as set A), "
      f"{sum(len(p['contexts']) for p in pool_b)} chunks -> {OUT}")
print("checks passed: no overlap with set A, none of set B's abstracts are distractors, no duplicates")
