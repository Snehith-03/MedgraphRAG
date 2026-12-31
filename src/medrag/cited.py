"""Cited answers (C4 part 1): ONE LLM call returns a decision plus evidence sentences that cite passage numbers.

Works with any retriever that has .retrieve(question) -> list of chunks (FlatRAG, TreeRAG).
"""
import re
import time

SYSTEM = ("You are a biomedical question-answering assistant. Use ONLY the numbered passages provided. "
          "The passages are an abstract without its conclusion, so judge from the reported evidence: "
          "answer yes or no when the evidence leans one way, and maybe only when it is mixed or inconclusive.")

PROMPT = """Passages:
{context}

Question: {question}

Reply in exactly this format and nothing else:
DECISION: yes, no, or maybe
EVIDENCE:
- <one sentence stating a fact from the passages that supports your decision> [passage number]
- <optional second sentence> [passage number]
Every evidence sentence must end with the number of the passage it comes from, for example [2]."""


def parse_cited(text: str) -> dict:
    """-> {decision, evidence: [{text, cites: [int]}]}. decision='unparsed' if absent."""
    m = re.search(r"DECISION:[\s*]*(yes|no|maybe)", text, flags=re.I)
    evidence = []
    for line in text.splitlines():
        line = line.strip()
        if re.match(r"^[-*•]\s+", line):
            body = re.sub(r"^[-*•]\s+", "", line)
            cites = [int(c) for c in re.findall(r"\[(\d+)\]", body)]
            clean = re.sub(r"\s*\[\d+\]", "", body).strip()
            if clean:
                evidence.append({"text": clean, "cites": cites})
    return {"decision": m.group(1).lower() if m else "unparsed", "evidence": evidence}


def answer_cited(rag, question: str) -> dict:
    """Retrieve with `rag`, ask for a cited answer (1 LLM call), parse it."""
    t0 = time.perf_counter()
    hits = rag.retrieve(question)
    retrieval_s = time.perf_counter() - t0
    context = "\n".join(f"[{i + 1}] {c['text']}" for i, c in enumerate(hits))
    before = rag.llm.stats["calls"]
    reply = rag.llm.chat(PROMPT.format(context=context, question=question), system=SYSTEM)
    parsed = parse_cited(reply["text"])
    return {**parsed, "raw_reply": reply["text"], "retrieved_chunk_ids": [c["chunk_id"] for c in hits],
            "retrieved_pubids": sorted({c["pubid"] for c in hits}),
            "passages": [c["text"] for c in hits],
            "comparisons": rag.last_comparisons, "llm_calls": rag.llm.stats["calls"] - before,
            "cached": reply["cached"], "latency_s": retrieval_s + reply["latency_s"]}
