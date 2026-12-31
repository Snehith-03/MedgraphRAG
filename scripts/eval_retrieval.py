"""Retrieval-only comparison (NO LLM calls): flat vs tag-tree, measured against the gold abstract.
Run from repo root:  python scripts/eval_retrieval.py dev      (design work: 200 dev questions)
                     python scripts/eval_retrieval.py eval     (the 100 held-out eval questions; use sparingly)
Columns: gold abstract in the final top-k chunks | gold abstract inside the candidate set the tree
narrowed to | comparisons per query (similarity computations) | candidate abstracts.
"""
import json
import pickle
import sys

import numpy as np

sys.path.insert(0, "src")
from medrag.baseline import FlatRAG
from medrag.data import build_pool_chunks, load_pool, load_questions
from medrag.embed import Embedder
from medrag.treerag import TreeRAG

which = sys.argv[1] if len(sys.argv) > 1 else "dev"
K, TARGET = 5, 10
pool = load_pool()
chunks = build_pool_chunks(pool)
doc_of = {p["pubid"]: d for d, p in enumerate(pool)}
qs = ([json.loads(l) for l in open("data/processed/dev_200.jsonl", encoding="utf-8")]
      if which == "dev" else load_questions())
trees = {"complete": pickle.load(open("data/processed/tagtree.pkl", "rb")),
         "average": pickle.load(open("data/processed/tagtree_avg.pkl", "rb"))}
emb = Embedder()
print(f"SET={which} | pool: {len(pool)} abstracts, {len(chunks)} chunks | {len(qs)} questions | k={K}, target<={TARGET}\n")


class NoLLM:
    stats = {"calls": 0}


flat = FlatRAG(chunks, emb, NoLLM, k=K)
hits = [q["pubid"] in {c["pubid"] for c in flat.retrieve(q["question"])} for q in qs]
print(f"{'method':<34}{'gold top-k':>11}{'gold in cand.':>14}{'comparisons':>12}{'cand. abstracts':>16}")
print(f"{'flat':<34}{np.mean(hits):>11.2f}{'-':>14}{flat.last_comparisons:>12.0f}{len(pool):>16}")

for linkage in ("complete",):   # 'average' linkage was tested on dev and dropped (see EXPERIMENTS.md)
    tree = trees[linkage]
    for mode, nq in (("summary", 5), ("tags", 5), ("centroid", 5)):
        for beam in (1, 3, 10):
            rag = TreeRAG(chunks, emb, NoLLM, tree, k=K, target_size=TARGET, matrix=flat.matrix,
                          mode=mode, n_query_tags=nq, beam=beam)
            hit, cand_hit, comp, ncand = [], [], [], []
            for q in qs:
                h = rag.retrieve(q["question"])
                hit.append(q["pubid"] in {c["pubid"] for c in h})
                cand_hit.append(doc_of[q["pubid"]] in rag.last_candidate_docs)
                comp.append(rag.last_comparisons)
                ncand.append(rag.last_extra["n_candidate_abstracts"])
            name = f"{linkage}/{mode}/beam={beam}"
            print(f"{name:<34}{np.mean(hit):>11.2f}{np.mean(cand_hit):>14.2f}{np.mean(comp):>12.0f}{np.mean(ncand):>16.0f}")
