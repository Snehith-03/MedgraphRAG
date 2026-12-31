"""Download PubMedQA pqa_labeled (1000 expert-labelled Qs) and sample 100 with a fixed seed.

Output: data/processed/pubmedqa_100.jsonl  (one JSON object per line)
Fields: pubid, question, contexts (list[str]), long_answer, final_decision (yes/no/maybe)
Run from repo root:  python scripts/load_pubmedqa.py
"""
import json
import random
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

SEED = 42
N = 100
OUT = Path("data/processed/pubmedqa_100.jsonl")

path = hf_hub_download(
    repo_id="qiaojin/PubMedQA",
    filename="pqa_labeled/train-00000-of-00001.parquet",
    repo_type="dataset",
)
df = pd.read_parquet(path)
print("columns:", list(df.columns), "| rows:", len(df))
print("label counts (all 1000):", df["final_decision"].value_counts().to_dict())

rows = df.to_dict("records")
random.Random(SEED).shuffle(rows)
sample = rows[:N]

OUT.parent.mkdir(parents=True, exist_ok=True)
with OUT.open("w", encoding="utf-8") as f:
    for r in sample:
        ctx = r["context"]["contexts"]
        ctx_meshes = r["context"]["meshes"]
        rec = {
            "pubid": int(r["pubid"]),
            "question": r["question"],
            "contexts": [str(c) for c in ctx],
            "meshes": [str(m) for m in ctx_meshes],  # expert MeSH terms = free tags (used by the tag tree)
            "long_answer": r["long_answer"],
            "final_decision": r["final_decision"],
        }
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

labels = pd.Series([r["final_decision"] for r in sample]).value_counts().to_dict()
print(f"wrote {len(sample)} questions to {OUT} | label counts in sample: {labels}")
