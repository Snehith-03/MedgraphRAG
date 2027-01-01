"""Build tag trees over the pool and save them. Local only: zero LLM calls.
Run from repo root:  python scripts/build_tree.py
Output: data/processed/tagtree.pkl      (paper's all-pairs merge rule, 'complete')
        data/processed/tagtree_avg.pkl  (departure: average linkage)
"""
import json
import pickle
import sys
import time

sys.path.insert(0, "src")
from medrag.data import DATA_DIR
from medrag.embed import Embedder
from medrag.tagtree import add_summaries, build_tree, clean_tags

pool = [json.loads(l) for l in open(DATA_DIR / "pool.jsonl", encoding="utf-8")]
tags_per_doc = [p["meshes"] for p in pool]

t0 = time.time()
emb = Embedder()
uniq = sorted({t for tags in tags_per_doc for t in clean_tags(tags)})
vecs = emb.encode(uniq)
tag_vec = dict(zip(uniq, vecs))
print(f"{len(pool)} abstracts | {len(uniq)} unique MeSH tags embedded ({time.time() - t0:.0f}s)")

for linkage, fname in (("complete", "tagtree.pkl"), ("average", "tagtree_avg.pkl")):
    t1 = time.time()
    tree = build_tree(tags_per_doc, tag_vec, max_layers=12, top_frac=0.2, linkage=linkage)
    add_summaries(tree, emb)
    tree.tag_names = uniq   # tag vocabulary, used to turn a question into query tags
    tree.tag_mat = vecs     # (n_tags, 384) unit vectors
    sizes = tree.layer_sizes()
    print(f"[{linkage}] built in {time.time() - t1:.0f}s | layer sizes: {sizes} | top-layer nodes: {sizes[-1]}")
    top = sorted(tree.layers[-1], key=lambda i: -len(tree.nodes[i].members))[:3]
    for i in top:
        n = tree.nodes[i]
        print(f"    top node {i}: {len(n.members)} abstracts | {n.summary[:110]}")
    with open(DATA_DIR / fname, "wb") as f:
        pickle.dump(tree, f)
    print(f"    saved {DATA_DIR / fname}")
