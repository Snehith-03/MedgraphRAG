"""Tests for the statistics helpers in scripts/analyze_set_b.py (standard library only, so CI can run them)."""
import importlib.util
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location("analyze_set_b", Path(__file__).resolve().parents[1] / "scripts" / "analyze_set_b.py")
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)


class TestStats(unittest.TestCase):
    def test_mcnemar_matches_the_logged_value(self):
        # EXP-003: only flat correct 10, only tree correct 4 -> p = 0.180 in the experiment log
        a = [True] * 10 + [False] * 4
        b = [False] * 10 + [True] * 4
        only_a, only_b, p = A.mcnemar(a, b)
        self.assertEqual((only_a, only_b), (10, 4))
        self.assertAlmostEqual(p, 0.180, places=3)

    def test_mcnemar_no_disagreement_is_p_one(self):
        self.assertEqual(A.mcnemar([True, False], [True, False])[2], 1.0)

    def test_wilson_brackets_the_proportion(self):
        lo, hi = A.wilson(61, 100)
        self.assertLess(lo, 0.61)
        self.assertGreater(hi, 0.61)
        self.assertAlmostEqual(lo, 0.513, places=2)

    def test_bootstrap_mean_is_exact_and_repeatable(self):
        d = [1, 0, 0, -1, 1, 0, 0, 0, 1, 0]
        g1 = A.bootstrap_gap(d, resamples=500, seed=1)
        g2 = A.bootstrap_gap(d, resamples=500, seed=1)
        self.assertEqual(g1, g2)
        self.assertAlmostEqual(g1[0], 0.2)
        self.assertLessEqual(g1[1], g1[0])
        self.assertGreaterEqual(g1[2], g1[0])


if __name__ == "__main__":
    unittest.main()
