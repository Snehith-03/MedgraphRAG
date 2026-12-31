"""Tag-tree RAG: same prompt, same LLM, same k as FlatRAG. Only the retrieval step differs.

Retrieve = embed the question, search the tag tree top-down (greedy when beam=1, as in the paper) to
nodes of at most `target_size` abstracts, then rank only THOSE abstracts' chunks and keep the top k.
"""
import numpy as np

from medrag.baseline import FlatRAG


class TreeRAG(FlatRAG):
    def __init__(self, chunks, embedder, llm, tree, k=5, target_size=10, matrix=None,
                 mode="summary", n_query_tags=5, beam=1):
        """mode='summary': compare question embedding with each node's tag-summary embedding.
        mode='tags': turn the question into its n nearest MeSH tags (embedding lookup, no LLM), then
        score a node by the mean pairwise cosine between query tags and the node's tags (paper's formula).
        beam=1 is the paper's greedy argmax; beam>1 keeps several branches (departure)."""
        super().__init__(chunks, embedder, llm, k=k, matrix=matrix)
        self.tree, self.target_size, self.mode = tree, target_size, mode
        self.n_query_tags, self.beam = n_query_tags, beam
        self.doc_chunks = {}
        for idx, c in enumerate(chunks):
            self.doc_chunks.setdefault(c["doc"], []).append(idx)

    def _centroid(self, node):
        """Normalised mean of the chunk embeddings of every abstract under `node` (cached)."""
        cache = self.__dict__.setdefault("_cent", {})
        if node.id not in cache:
            idx = [i for d in node.members for i in self.doc_chunks[d]]
            v = self.matrix[idx].mean(axis=0)
            cache[node.id] = v / (np.linalg.norm(v) + 1e-9)
        return cache[node.id]

    def retrieve(self, question: str):
        qv = self.embedder.encode([question])[0]
        if self.mode == "tags":
            top = np.argsort(-(self.tree.tag_mat @ qv))[: self.n_query_tags]
            q_tags = self.tree.tag_mat[top].mean(axis=0)
            score = lambda node: q_tags @ node.mean()  # mean pairwise cosine of unit vectors
        elif self.mode == "centroid":
            score = lambda node: qv @ self._centroid(node)  # content centroid of the node's abstracts
        else:
            score = lambda node: qv @ node.summary_vec
        nodes, scored = self.tree.search(score, self.target_size, self.beam)
        docs = sorted({d for n in nodes for d in n.members})
        cand = [i for d in docs for i in self.doc_chunks[d]]
        scores = self.matrix[cand] @ qv
        top = [cand[j] for j in np.argsort(-scores)[: self.k]]
        self.last_comparisons = scored + len(cand)  # nodes scored on the way down + chunks ranked
        self.last_extra = {"n_nodes": len(nodes), "n_candidate_abstracts": len(docs),
                           "node_summaries": [n.summary for n in nodes]}
        self.last_candidate_docs = set(docs)
        return [self.chunks[i] for i in top]
