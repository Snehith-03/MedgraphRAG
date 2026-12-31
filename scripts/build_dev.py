"""Dev set for retrieval design: 200 questions taken from DISTRACTOR abstracts (never the 100 eval ones).
Their abstracts are already in the pool, so retrieval can be tuned here without touching the eval set.
Output: data/processed/dev_200.jsonl {pubid, question}
"""
import json
import random

import pandas as pd
from huggingface_hub import hf_hub_download

pool = [json.loads(l) for l in open("data/processed/pool.jsonl", encoding="utf-8")]
distractor_ids = {p["pubid"] for p in pool if not p["is_eval"]}
unl = pd.read_parquet(hf_hub_download("qiaojin/PubMedQA", "pqa_unlabeled/train-00000-of-00001.parquet", repo_type="dataset"))
qmap = {int(r["pubid"]): r["question"] for r in unl.to_dict("records") if int(r["pubid"]) in distractor_ids}
ids = sorted(qmap)
dev = random.Random(7).sample(ids, 200)
with open("data/processed/dev_200.jsonl", "w", encoding="utf-8") as f:
    for pid in dev:
        f.write(json.dumps({"pubid": pid, "question": qmap[pid]}, ensure_ascii=False) + "\n")
print("wrote 200 dev questions; example:", qmap[dev[0]])
