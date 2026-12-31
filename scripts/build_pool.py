"""Build the retrieval pool: the 100 evaluation abstracts + N distractor abstracts.

Distractors come from PubMedQA's pqa_unlabeled (same dataset, MIT per repo; abstracts + MeSH only,
no labels needed). They make retrieval a real search problem: the right abstract must be found among
~N+100 instead of 100. Excludes anything in the 1000-question labelled set.
Run from repo root:  python scripts/build_pool.py [N_distractors]
Output: data/processed/pool.jsonl  {pubid, contexts, meshes, is_eval}
"""
import json
import random
import sys
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

SEED = 42
N = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
OUT = Path("data/processed/pool.jsonl")

eval_q = [json.loads(l) for l in open("data/processed/pubmedqa_100.jsonl", encoding="utf-8")]
eval_ids = {q["pubid"] for q in eval_q}

lab = pd.read_parquet(hf_hub_download("qiaojin/PubMedQA", "pqa_labeled/train-00000-of-00001.parquet", repo_type="dataset"))
labelled_ids = set(lab["pubid"].astype(int))

unl = pd.read_parquet(hf_hub_download("qiaojin/PubMedQA", "pqa_unlabeled/train-00000-of-00001.parquet", repo_type="dataset"))
print("unlabeled columns:", list(unl.columns), "| rows:", len(unl))

cands = []
for r in unl.to_dict("records"):
    pid = int(r["pubid"])
    ctx = r["context"]
    if pid in labelled_ids or not len(ctx["contexts"]) or not len(ctx["meshes"]):
        continue
    cands.append({"pubid": pid, "contexts": [str(c) for c in ctx["contexts"]],
                  "meshes": [str(m) for m in ctx["meshes"]], "is_eval": False})
print("usable distractor candidates:", len(cands))
random.Random(SEED).shuffle(cands)
distractors = cands[:N]

pool = [{"pubid": q["pubid"], "contexts": q["contexts"], "meshes": q["meshes"], "is_eval": True}
        for q in eval_q] + distractors
OUT.parent.mkdir(parents=True, exist_ok=True)
with OUT.open("w", encoding="utf-8") as f:
    for p in pool:
        f.write(json.dumps(p, ensure_ascii=False) + "\n")
n_chunks = sum(len(p["contexts"]) for p in pool)
print(f"wrote {len(pool)} abstracts ({len(eval_q)} eval + {len(distractors)} distractors), {n_chunks} chunks -> {OUT}")
