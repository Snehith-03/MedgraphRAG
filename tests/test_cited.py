"""Parser and checker-logic tests. No model, no network. Run: python -m unittest discover tests"""
import unittest

from medrag.cited import parse_cited
from medrag.support import check_evidence


class FakeChecker:
    """Pretends passage text containing the word 'yes' entails everything."""
    def entail_prob(self, premises, hypotheses):
        import numpy as np
        return np.array([0.9 if "yes" in p else 0.1 for p in premises])


class ParseTests(unittest.TestCase):
    def test_normal_reply(self):
        r = parse_cited("DECISION: No\nEVIDENCE:\n- Rates did not differ [2].\n- Only 12 patients were included [1][3].")
        self.assertEqual(r["decision"], "no")
        self.assertEqual(r["evidence"][0], {"text": "Rates did not differ.", "cites": [2]})
        self.assertEqual(r["evidence"][1]["cites"], [1, 3])

    def test_markdown_bold_and_missing_citation(self):
        r = parse_cited("**DECISION:** **maybe**\nEVIDENCE:\n* Results were mixed.")
        self.assertEqual(r["decision"], "maybe")
        self.assertEqual(r["evidence"][0]["cites"], [])

    def test_garbage(self):
        r = parse_cited("I cannot answer this.")
        self.assertEqual((r["decision"], r["evidence"]), ("unparsed", []))


class CheckTests(unittest.TestCase):
    passages = ["yes this passage supports it", "unrelated text", "more yes text"]

    def test_supported_unsupported_invalid_and_uncited(self):
        ev = [{"text": "a", "cites": [1]}, {"text": "b", "cites": [2]},
              {"text": "c", "cites": [9]}, {"text": "d", "cites": []}, {"text": "e", "cites": [1, 9]}]
        r = check_evidence(FakeChecker(), ev, self.passages)
        self.assertEqual([x["supported"] for x in r], [True, False, False, False, False])
        self.assertEqual([x["citations_valid"] for x in r], [True, True, False, False, False])
        self.assertEqual([x["has_citation"] for x in r], [True, True, True, False, True])

    def test_multiple_cites_use_joined_premise(self):
        r = check_evidence(FakeChecker(), [{"text": "a", "cites": [2, 3]}], self.passages)
        self.assertTrue(r[0]["supported"])  # passage 3 contains 'yes'


class ShortPremiseChecker:
    """Mimics a real NLI model's weakness: only short premises containing 'yes' are recognised."""
    def entail_prob(self, premises, hypotheses):
        import numpy as np
        return np.array([0.9 if ("yes" in p and len(p) < 40) else 0.1 for p in premises])


class WindowTests(unittest.TestCase):
    long_passage = ["Background text here. The yes finding is here. More unrelated words follow after it."]

    def test_window_finds_sentence_that_whole_passage_misses(self):
        ev = [{"text": "x", "cites": [1]}]
        whole = check_evidence(ShortPremiseChecker(), ev, self.long_passage, premise="passage")
        win = check_evidence(ShortPremiseChecker(), ev, self.long_passage, premise="window")
        self.assertFalse(whole[0]["supported"])
        self.assertTrue(win[0]["supported"])
        self.assertEqual(win[0]["best_premise"], "The yes finding is here.")

    def test_split_sentences(self):
        from medrag.support import split_sentences
        self.assertEqual(split_sentences("A b. C d (p<0.01). E f."), ["A b.", "C d (p<0.01).", "E f."])

    def test_split_keeps_no_dot_number_together(self):  # bug from EXP-006: "no. 1" was cut in half
        from medrag.support import split_sentences
        s = "Patients with ASA no. 1 did best. They were young."
        self.assertEqual(split_sentences(s), ["Patients with ASA no. 1 did best.", "They were young."])
        self.assertEqual(len(split_sentences("Mortality was 3% vs. 5% in controls. Next sentence.")), 2)
        self.assertEqual(len(split_sentences("Smith et al. Reported more. Next.")), 2)

    def test_split_still_splits_after_the_word_no(self):  # the fix must not glue real sentences together
        from medrag.support import split_sentences
        self.assertEqual(split_sentences("The answer was no. The next one was yes."),
                         ["The answer was no.", "The next one was yes."])

    def test_split_glued_section_label(self):  # bug from EXP-006: "relevant.AIM:" had no space
        from medrag.support import split_sentences
        self.assertEqual(split_sentences("It is relevant.AIM: To study X."), ["It is relevant.", "AIM: To study X."])

    def test_windows_span(self):
        from medrag.support import windows
        s = "A a. B b. C c. D d."
        self.assertEqual(len(windows(s)), 4 + 3)          # default span 2: 4 sentences + 3 pairs
        self.assertEqual(len(windows(s, span=3)), 4 + 3 + 2)  # span 3 adds 2 triples
        self.assertIn("A a. B b. C c.", windows(s, span=3))


if __name__ == "__main__":
    unittest.main()
