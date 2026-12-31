"""LLM-scan retrieval: OUR reimplementation of the public MedGraphRAG repo's retrieval idea (C3 cost check).

What the audit says the repo does (docs/REPO_AUDIT.md, files read only): for every stored Summary node, one LLM call
rates how similar that summary is to the question ("very similar" ... "totally not similar"); the best-rated summary wins.
So calls per query grow with N, the number of stored summaries (repo formula: about Q + N + 2).

This is NOT the repo's code (that needs Neo4j and GPT-4). It is the same cost shape, built to measure on our LLM:
  * N rating calls per query (one per abstract), all through the cached, counted LLM client;
  * the "summary" is the abstract's first section (the repo also compares only a summary's first chunk).
"""
import re

SYSTEM = ("You rate how similar a stored medical text is to a question. "
          "Reply with exactly one of: very similar, similar, somewhat similar, not similar, totally not similar.")
# longest phrases first, so "totally not similar" is not read as "not similar", nor "not similar" as "similar"
SCORES = {"totally not similar": 0, "not similar": 1, "somewhat similar": 2, "very similar": 4, "similar": 3}
_PATTERN = re.compile("|".join(re.escape(k) for k in sorted(SCORES, key=len, reverse=True)))


def parse_rating(reply: str):
    """Return the score 0..4, or None if no rating phrase is found."""
    m = _PATTERN.search(reply.lower())
    return SCORES[m.group(0)] if m else None


def scan(llm, question: str, summaries: list[str]) -> dict:
    """One LLM call per summary; pick the best-rated one (ties: first in list order, as an argmax would)."""
    scores, unparsed, request_s = [], 0, 0.0
    for s in summaries:
        r = llm.chat(f"Question: {question}\n\nStored text: {s}\n\nHow similar is the stored text to the question?",
                     system=SYSTEM)
        sc = parse_rating(r["text"])
        unparsed += sc is None
        scores.append(0 if sc is None else sc)
        if not r["cached"]:
            request_s += r["latency_s"]
    best = max(range(len(scores)), key=lambda i: (scores[i], -i))
    return {"best": best, "scores": scores, "llm_calls": len(summaries), "unparsed": unparsed,
            "request_s": request_s, "n_top_tied": sum(sc == scores[best] for sc in scores)}
