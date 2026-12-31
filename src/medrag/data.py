"""Load the 100 sampled PubMedQA questions and build the shared retrieval corpus."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
QUESTIONS_FILE = ROOT / "data" / "processed" / "pubmedqa_100.jsonl"


def load_questions(path: Path = QUESTIONS_FILE) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


POOL_FILE = ROOT / "data" / "processed" / "pool.jsonl"


def load_pool(path: Path = POOL_FILE) -> list[dict]:
    """The retrieval pool: eval abstracts + distractors. Index in this list = 'doc' id."""
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def build_pool_chunks(pool: list[dict]) -> list[dict]:
    """One chunk per abstract section; 'doc' = index of the abstract in the pool."""
    return [{"chunk_id": f"{p['pubid']}_{i}", "pubid": p["pubid"], "doc": d, "text": t}
            for d, p in enumerate(pool) for i, t in enumerate(p["contexts"])]


def build_chunks(questions: list[dict]) -> list[dict]:
    """Pooled corpus: every abstract section of every question becomes one chunk.

    Each chunk remembers its source abstract (pubid) so we can check later whether
    retrieval found the abstract that belongs to the question.
    NOTE: long_answer is deliberately NOT included: it contains the conclusion (answer leak).
    """
    chunks = []
    for q in questions:
        for i, text in enumerate(q["contexts"]):
            chunks.append({"chunk_id": f"{q['pubid']}_{i}", "pubid": q["pubid"], "text": text})
    return chunks
