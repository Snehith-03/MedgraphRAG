"""Smoke test: one real call, then the same call again (must be a cache hit).
Run from repo root:  python scripts/test_llm.py [gemini|groq]
"""
import sys

sys.path.insert(0, "src")
from medrag.llm import LLM

llm = LLM(provider=sys.argv[1] if len(sys.argv) > 1 else None)
q = "Answer with one word, yes or no: is aspirin an NSAID?"
for i in (1, 2):
    r = llm.chat(q)
    print(f"call {i}: {r['text'].strip()!r} cached={r['cached']} latency={r['latency_s']:.2f}s")
print(llm.provider, llm.model, llm.stats)
