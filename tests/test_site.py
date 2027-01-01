"""Guards for the public replay website data (site/replay.js). Needs only the standard library, so CI can run it.

The point: this file is published on the internet, so a mistake here is public. These tests fail if the file ever
carries evidence-sentence text (copied from PubMed abstracts), a partial set of questions, or a link that is not PubMed.
"""
import json
import re
import unittest
from pathlib import Path

SITE = Path(__file__).resolve().parents[1] / "site"


def load():
    raw = (SITE / "replay.js").read_text(encoding="utf-8")
    return raw, json.loads(raw[raw.index("{"):raw.rindex("}") + 1])


def walk(x):
    """Yield every dict key in a nested structure."""
    if isinstance(x, dict):
        for k, v in x.items():
            yield k
            yield from walk(v)
    elif isinstance(x, list):
        for v in x:
            yield from walk(v)


class TestReplayData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw, cls.data = load()

    def test_no_evidence_text_is_published(self):
        self.assertFalse(self.data["with_text"], "replay.js was exported with --with-text: do not publish it")
        keys = set(walk(self.data["results"]))
        for forbidden in ("text", "passage", "passages", "raw_reply", "best_premise"):
            self.assertNotIn(forbidden, keys)

    def test_all_questions_and_complete_methods(self):
        qs = self.data["questions"]
        self.assertEqual(len(qs), 100)
        self.assertTrue(self.data["methods"])
        for m in self.data["methods"]:
            rows = self.data["results"][m["id"]]
            self.assertEqual(len(rows), 100, f"{m['id']} must cover all 100 questions, never a partial set")
            self.assertEqual([r["i"] for r in rows], list(range(100)))
            self.assertEqual(m["n"], 100)

    def test_every_link_is_pubmed(self):
        pat = re.compile(r"^https://pubmed\.ncbi\.nlm\.nih\.gov/\d+/$")
        for q in self.data["questions"]:
            self.assertRegex(q["url"], pat)
        for rows in self.data["results"].values():
            for r in rows:
                for p in r["retrieved"]:
                    self.assertRegex(p["url"], pat)

    def test_summary_numbers_match_the_rows(self):
        gold = {q["i"]: q["gold"] for q in self.data["questions"]}
        for m in self.data["methods"]:
            rows = self.data["results"][m["id"]]
            self.assertEqual(m["correct"], sum(r["decision"] == gold[r["i"]] for r in rows))
            sents = [e for r in rows for e in r["evidence"] if e["valid"] and e["supported"] is not None]
            self.assertEqual(m["sentences"], len(sents))
            self.assertEqual(m["supported"], sum(e["supported"] for e in sents))
            self.assertEqual(m["source_retrieved"], sum(r["source_retrieved"] for r in rows))

    def test_no_dates_or_secrets(self):
        self.assertIsNone(re.search(r"20\d\d-\d\d-\d\d", self.raw))
        self.assertIsNone(re.search(r"AIza[0-9A-Za-z_-]{20,}|gsk_[0-9A-Za-z]{20,}", self.raw))

    def test_every_llm_call_count_is_one(self):
        for rows in self.data["results"].values():
            self.assertTrue(all(r["llm_calls"] == 1 for r in rows))


if __name__ == "__main__":
    unittest.main()
