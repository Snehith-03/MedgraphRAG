"""Pipeline tests with fakes: no model, no key, no network. Run: python -m unittest discover tests"""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from medrag.pipeline import MedRAG, chunk_matrix, pubmed_url


class FakeLLM:
    def __init__(self, reply):
        self.reply, self.stats = reply, {"calls": 0, "cache_hits": 0}

    def chat(self, prompt, system="", temperature=0.0):
        self.stats["calls"] += 1
        return {"text": self.reply, "cached": False, "latency_s": 0.4}


class FakeRag:
    """Stands in for FlatRAG/TreeRAG: returns two fixed chunks and records what a real retriever would."""
    def __init__(self, reply):
        self.llm, self.last_comparisons, self.last_extra = FakeLLM(reply), 3685, {"n_nodes": 2}
        self.chunks = [{"chunk_id": "111_0", "pubid": 111, "text": "yes this passage supports it"},
                       {"chunk_id": "222_1", "pubid": 222, "text": "unrelated text"}]

    def retrieve(self, question):
        return self.chunks


class FakeChecker:
    """Passage text containing 'yes' entails everything (same idea as in test_cited)."""
    def entail_prob(self, premises, hypotheses):
        return np.array([0.9 if "yes" in p else 0.1 for p in premises])


REPLY = "DECISION: yes\nEVIDENCE:\n- Supported fact [1].\n- Unsupported fact [2]."


class AskTests(unittest.TestCase):
    def test_full_answer_structure(self):
        r = MedRAG(FakeRag(REPLY), "tree-tuned", FakeChecker()).ask("q?")
        self.assertEqual((r["decision"], r["method"], r["question"]), ("yes", "tree-tuned", "q?"))
        self.assertEqual([e["supported"] for e in r["evidence"]], [True, False])
        self.assertFalse(r["all_supported"])
        self.assertEqual(r["passages"][0], {"n": 1, "chunk_id": "111_0", "pubid": "111", "url": pubmed_url("111"),
                                            "text": "yes this passage supports it"})
        self.assertEqual((r["stats"]["comparisons"], r["stats"]["llm_calls"]), (3685, 1))  # one LLM call per query
        self.assertEqual(r["stats"]["tree"], {"n_nodes": 2})

    def test_all_supported_true_when_every_sentence_is(self):
        r = MedRAG(FakeRag("DECISION: no\nEVIDENCE:\n- Fact [1]."), "flat", FakeChecker()).ask("q?")
        self.assertTrue(r["all_supported"])

    def test_check_false_skips_the_checker_but_still_validates_citations(self):
        class Boom:
            def entail_prob(self, *a):
                raise AssertionError("the checker must not run when check=False")
        r = MedRAG(FakeRag("DECISION: yes\nEVIDENCE:\n- Fact [1].\n- Bad cite [9]."), "flat", Boom()).ask("q?", check=False)
        self.assertEqual([e["supported"] for e in r["evidence"]], [None, None])
        self.assertEqual([e["citations_valid"] for e in r["evidence"]], [True, False])
        self.assertIsNone(r["all_supported"])

    def test_unparsed_reply_is_reported_not_crashed(self):
        r = MedRAG(FakeRag("I cannot answer."), "flat", FakeChecker()).ask("q?")
        self.assertEqual((r["decision"], r["evidence"], r["all_supported"]), ("unparsed", [], None))


class MatrixCacheTests(unittest.TestCase):
    class CountingEmbedder:
        calls = 0

        def encode(self, texts):
            self.calls += 1
            return np.ones((len(texts), 4), dtype="float32")

    def test_embeds_once_then_loads_from_disk(self):
        chunks = [{"chunk_id": "1_0", "text": "a"}, {"chunk_id": "1_1", "text": "b"}]
        emb = self.CountingEmbedder()
        with tempfile.TemporaryDirectory() as d:
            a = chunk_matrix(chunks, emb, Path(d), "m")
            b = chunk_matrix(chunks, emb, Path(d), "m")
            self.assertEqual(emb.calls, 1)  # the second call came from the saved file
            self.assertTrue(np.array_equal(a, b))
            chunk_matrix(chunks, emb, Path(d), "other-model")  # a different model must not reuse the file
            self.assertEqual(emb.calls, 2)
            chunk_matrix(chunks + [{"chunk_id": "2_0", "text": "c"}], emb, Path(d), "m")  # nor a different pool
            self.assertEqual(emb.calls, 3)


if __name__ == "__main__":
    unittest.main()
