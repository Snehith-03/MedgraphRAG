"""LLM-scan tests. No model, no network. Run: python -m unittest discover tests"""
import unittest

from medrag.llmscan import parse_rating, scan


class FakeLLM:
    """Rates a summary 'very similar' if it contains the word 'match', else 'not similar'. Counts calls."""
    def __init__(self):
        self.calls = 0

    def chat(self, prompt, system="", temperature=0.0):
        self.calls += 1
        return {"text": "Very similar." if "match" in prompt.split("Stored text:")[1] else "not similar",
                "cached": False, "latency_s": 0.5}


class ParseTests(unittest.TestCase):
    def test_overlapping_phrases(self):  # "totally not similar" contains "not similar", which contains "similar"
        self.assertEqual(parse_rating("totally not similar"), 0)
        self.assertEqual(parse_rating("Not similar."), 1)
        self.assertEqual(parse_rating("somewhat similar"), 2)
        self.assertEqual(parse_rating("Similar"), 3)
        self.assertEqual(parse_rating("**very similar**"), 4)

    def test_unparsed(self):
        self.assertIsNone(parse_rating("I cannot say"))


class ScanTests(unittest.TestCase):
    def test_one_call_per_summary_and_best_is_picked(self):
        llm = FakeLLM()
        r = scan(llm, "q", ["a", "b", "a match here", "c"])
        self.assertEqual(llm.calls, 4)          # calls grow with N: this is the cost the C3 check measures
        self.assertEqual((r["best"], r["llm_calls"]), (2, 4))

    def test_ties_go_to_first_and_are_reported(self):
        r = scan(FakeLLM(), "q", ["match 1", "x", "match 2"])
        self.assertEqual((r["best"], r["n_top_tied"]), (0, 2))


if __name__ == "__main__":
    unittest.main()
