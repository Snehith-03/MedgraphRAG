"""Baseline: standard (flat) RAG. Retrieve top-k chunks by cosine similarity, then ONE LLM call."""
import re
import time

import numpy as np

SYSTEM = ("You are a biomedical question-answering assistant. "
          "Answer using ONLY the provided context. The context is an abstract without its conclusion, "
          "so judge from the reported evidence: answer yes or no when the evidence leans one way, "
          "and answer maybe only when the evidence is mixed or inconclusive.")

PROMPT = """Context:
{context}

Question: {question}

Reply with exactly one word: yes, no, or maybe."""


def parse_decision(text: str) -> str:
    """First yes/no/maybe in the reply; 'unparsed' (counted wrong) if none."""
    m = re.search(r"\b(yes|no|maybe)\b", text.lower())
    return m.group(1) if m else "unparsed"


class FlatRAG:
    def __init__(self, chunks, embedder, llm, k=5, matrix=None):
        self.chunks, self.embedder, self.llm, self.k = chunks, embedder, llm, k
        # (n_chunks, 384); pass a precomputed matrix to avoid re-embedding the whole pool
        self.matrix = matrix if matrix is not None else embedder.encode([c["text"] for c in chunks])
        self.last_comparisons, self.last_extra = 0, {}

    def retrieve(self, question: str):
        qv = self.embedder.encode([question])[0]
        scores = self.matrix @ qv  # cosine similarity (vectors are unit length)
        top = np.argsort(-scores)[: self.k]
        self.last_comparisons = len(self.chunks)  # similarity computations this query needed
        self.last_extra = {}
        return [self.chunks[i] for i in top]

    def answer(self, question: str) -> dict:
        t0 = time.perf_counter()
        hits = self.retrieve(question)
        retrieval_s = time.perf_counter() - t0
        context = "\n".join(f"[{i + 1}] {c['text']}" for i, c in enumerate(hits))
        before = self.llm.stats["calls"]
        reply = self.llm.chat(PROMPT.format(context=context, question=question), system=SYSTEM)
        return {
            "prediction": parse_decision(reply["text"]),
            "raw_reply": reply["text"],
            "retrieved_chunk_ids": [c["chunk_id"] for c in hits],
            "retrieved_pubids": sorted({c["pubid"] for c in hits}),
            "comparisons": self.last_comparisons,
            "extra": self.last_extra,
            "llm_calls": self.llm.stats["calls"] - before,  # 0 if served from cache
            "cached": reply["cached"],
            "latency_s": retrieval_s + reply["latency_s"],  # retrieval + LLM request (0 if cached)
        }
