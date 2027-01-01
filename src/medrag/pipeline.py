"""ask(): ONE entry point that joins the three parts of the project.

    question -> retrieval (flat RAG or tag tree) -> cited answer (1 LLM call) -> citation check (local NLI)

Everything it calls already exists and is tested on its own (baseline.py, treerag.py, cited.py, support.py).
This file only connects them and returns one plain dictionary, so a command line tool, a demo page and the
tests all use the same thing.

    from medrag.pipeline import ask
    r = ask("Does X improve Y?", method="tree-tuned")
    r["decision"], r["evidence"], r["passages"], r["stats"]
"""
import hashlib
import pickle
import time
from pathlib import Path

import numpy as np

from medrag.baseline import FlatRAG
from medrag.cited import answer_cited
from medrag.data import DATA_DIR, ROOT, build_pool_chunks, load_pool
from medrag.support import check_evidence
from medrag.treerag import TreeRAG

# The three retrieval settings that were frozen on the dev set and evaluated (EXP-003). Only retrieval differs.
METHODS = {"flat": None,
           "tree-tuned": dict(mode="centroid", beam=10),       # content centroid, keep 10 branches
           "tree-faithful": dict(mode="summary", beam=1)}      # paper-style greedy on tag summaries
K = 5
TREE_FILE = DATA_DIR / "tagtree.pkl"
MATRIX_DIR = ROOT / "data" / "cache"


def pubmed_url(pubid) -> str:
    return f"https://pubmed.ncbi.nlm.nih.gov/{pubid}/"


def chunk_matrix(chunks, embedder, cache_dir: Path = MATRIX_DIR, model_name: str = "") -> np.ndarray:
    """Embeddings of every chunk, saved to disk so the 3,685 chunks are embedded once, not on every start-up.
    The file name carries a hash of the chunk ids and the embedding model, so a different pool or model
    never loads a stale matrix."""
    key = hashlib.sha256((model_name + "|" + "\n".join(c["chunk_id"] for c in chunks)).encode()).hexdigest()[:16]
    path = cache_dir / f"chunk_matrix_{key}.npy"
    if path.exists():
        return np.load(path)
    matrix = embedder.encode([c["text"] for c in chunks])
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(path, matrix)
    return matrix


class MedRAG:
    def __init__(self, rag, method: str, checker=None):
        """rag: a FlatRAG or TreeRAG. checker: anything with entail_prob(premises, hypotheses); loaded on first use if None."""
        self.rag, self.method, self.checker = rag, method, checker

    @classmethod
    def build(cls, method: str = "tree-tuned", cache_only: bool = False, k: int = K):
        """Load the pool, the embedder, the LLM client and (for the tree methods) the saved tag tree."""
        if method not in METHODS:
            raise ValueError(f"method must be one of {sorted(METHODS)}")
        from medrag.embed import MODEL_NAME, Embedder
        from medrag.llm import LLM
        chunks = build_pool_chunks(load_pool())
        emb, llm = Embedder(), LLM()
        llm.cache_only = cache_only
        matrix = chunk_matrix(chunks, emb, model_name=MODEL_NAME)
        if method == "flat":
            rag = FlatRAG(chunks, emb, llm, k=k, matrix=matrix)
        else:
            tree = pickle.load(open(TREE_FILE, "rb"))
            rag = TreeRAG(chunks, emb, llm, tree, k=k, target_size=10, matrix=matrix, **METHODS[method])
        return cls(rag, method)

    def ask(self, question: str, check: bool = True) -> dict:
        """Answer one question. check=False skips the NLI model (no model load, faster)."""
        t0 = time.perf_counter()
        r = answer_cited(self.rag, question)  # retrieval + ONE LLM call + parse
        if check and r["evidence"]:
            if self.checker is None:
                from medrag.support import SupportChecker
                self.checker = SupportChecker()
            evidence = check_evidence(self.checker, r["evidence"], r["passages"])
        else:
            evidence = [{"text": e["text"], "cites": e["cites"], "has_citation": bool(e["cites"]),
                         "citations_valid": bool(e["cites"]) and all(1 <= c <= len(r["passages"]) for c in e["cites"]),
                         "p_entail": None, "supported": None, "best_premise": None} for e in r["evidence"]]
        passages = [{"n": i + 1, "chunk_id": cid, "pubid": cid.split("_")[0], "url": pubmed_url(cid.split("_")[0]),
                     "text": text} for i, (cid, text) in enumerate(zip(r["retrieved_chunk_ids"], r["passages"]))]
        checked = check and bool(evidence)
        return {
            "question": question, "method": self.method, "decision": r["decision"],
            "evidence": evidence, "passages": passages,
            # None = the check did not run (check=False, or there was no evidence sentence to check)
            "all_supported": all(e["supported"] for e in evidence) if checked else None,
            "stats": {"comparisons": r["comparisons"], "llm_calls": r["llm_calls"], "cached": r["cached"],
                      "llm_latency_s": r["latency_s"], "total_s": round(time.perf_counter() - t0, 2),
                      "tree": dict(self.rag.last_extra)},
            "raw_reply": r["raw_reply"],
        }


_BUILT: dict = {}


def ask(question: str, method: str = "tree-tuned", check: bool = True, cache_only: bool = False) -> dict:
    """Convenience wrapper: builds the pipeline on first use and reuses it afterwards."""
    key = (method, cache_only)
    if key not in _BUILT:
        _BUILT[key] = MedRAG.build(method, cache_only=cache_only)
    return _BUILT[key].ask(question, check=check)
