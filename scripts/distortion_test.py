"""Can the citation checker catch SUBTLE distortions, not just wrong sources? (local only, 0 LLM calls)
  python scripts/distortion_test.py [--per-type 60] [--seed 5]
Takes evidence sentences the checker already judges SUPPORTED, makes a deliberately wrong version of each by a simple
rule, and checks the wrong version against the SAME cited passage. A good checker should reject (not 'support') it.
Edit types: number changed | word replaced by its opposite | negation inserted | hedge/qualifier removed or strengthened
| entity swapped (men/women...). Control: a HARMLESS edit (lower-case first letter, drop final full stop), which should
still be supported, so we know the checker is not just reacting to any change.
The wrong versions are rule-made, NOT what an LLM would write, and a few could stay true by coincidence; both are limits.
Prints a table plus a few examples; saves counts only (no text) to results/distortion_summary.json.
"""
import json
import math
import random
import re
import sys
from collections import defaultdict

sys.path.insert(0, "src")
sys.stdout.reconfigure(encoding="utf-8")
from medrag.support import SupportChecker, check_evidence

args = sys.argv[1:]
arg = lambda name, default: type(default)(args[args.index(name) + 1]) if name in args else default
PER_TYPE, SEED = arg("--per-type", 60), arg("--seed", 5)


def keep_case(src: str, new: str) -> str:
    return new.capitalize() if src[:1].isupper() else new


def swap_first(text, pairs):
    """Replace the first word found from `pairs` (both directions) by its partner; None if no word is found."""
    table = {}
    for a, b in pairs:
        table[a], table[b] = b, a
    m = re.search(r"\b(" + "|".join(sorted(map(re.escape, table), key=len, reverse=True)) + r")\b", text, flags=re.I)
    if not m:
        return None
    return text[:m.start()] + keep_case(m.group(0), table[m.group(0).lower()]) + text[m.end():]


def change_number(text):
    m = re.search(r"(?<![\w.])\d+(?:\.\d+)?(?!\w)", text)  # skips p-value fractions such as ".001"
    if not m:
        return None
    s = m.group(0)
    v = float(s)
    dec = len(s.split(".")[1]) if "." in s else 0
    new = v * 2 if v >= 1 else 1 - v  # clearly different, same number of decimals
    return text[:m.start()] + (f"{new:.{dec}f}") + text[m.end():]


def opposite_word(text):
    return swap_first(text, [("higher", "lower"), ("more", "less"), ("increased", "decreased"), ("increase", "decrease"),
                             ("greater", "smaller"), ("larger", "smaller"), ("better", "worse"), ("improved", "worsened"),
                             ("longer", "shorter"), ("positive", "negative"), ("fewer", "more"), ("earlier", "later")])


def insert_negation(text):
    if re.search(r"\b(not|no|never|none|neither|nor|without)\b|n't", text, flags=re.I):
        return None  # already negative: skip, so we never double-negate by accident
    m = re.search(r"\b(was|were|is|are|did|had|has|have|showed|found)\b", text)
    if not m:
        return None
    w = m.group(1)
    rep = {"showed": "did not show", "found": "did not find"}.get(w, w + " not")
    return text[:m.start()] + rep + text[m.end():]


def change_hedge(text):
    """Remove a restricting word (the claim becomes broader than the passage) or turn a hedge into certainty."""
    for pat, rep in [(r"\b(only|slightly|approximately|about|nearly|almost|at least|mainly|mostly|somewhat)\s+", ""),
                     (r"\b(may|might|could)\b", "will")]:
        m = re.search(pat, text, flags=re.I)
        if m:
            return text[:m.start()] + rep + text[m.end():]
    return None


def swap_entity(text):
    return swap_first(text, [("men", "women"), ("male", "female"), ("boys", "girls"), ("children", "adults"),
                             ("intervention", "control"), ("younger", "older"), ("mothers", "fathers")])


def harmless(text):
    return text[:1].lower() + text[1:].rstrip(".") if text[:1].isupper() else None


TYPES = {"number changed": change_number, "opposite word": opposite_word, "negation inserted": insert_negation,
         "hedge removed/strengthened": change_hedge, "entity swapped": swap_entity}
CONTROL = ("harmless edit (control)", harmless)


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


checker = SupportChecker()
items, seen = [], set()
for path in ("results/cited_flat.jsonl", "results/cited_tree-tuned.jsonl"):
    for r in (json.loads(l) for l in open(path, encoding="utf-8")):
        for ev in r["evidence"]:
            cites = sorted(set(ev["cites"]))
            if cites and all(1 <= c <= len(r["passages"]) for c in cites) and ev["text"] not in seen:
                seen.add(ev["text"])
                items.append({"text": ev["text"], "cites": cites, "passages": r["passages"]})

p_of = lambda it, text, span: check_evidence(checker, [{"text": text, "cites": it["cites"]}], it["passages"], span=span)[0]
originals = [it for it in items if p_of(it, it["text"], 2)["supported"]]  # start only from sentences judged supported
print(f"evidence sentences (unique): {len(items)} | judged supported at the start (span 2): {len(originals)}")

rng = random.Random(SEED)
summary, examples = {}, defaultdict(list)
for span in (2, 3):
    print(f"\n=== checker window span {span} (default is 2) ===")
    print(f"{'edit type':30} {'n':>4} {'rejected (good)':>16} {'95% interval':>14} {'still supported (missed)':>25}")
    for name, fn in list(TYPES.items()) + [CONTROL]:
        pool = [(it, fn(it["text"])) for it in originals]
        pool = [(it, new) for it, new in pool if new and new != it["text"]]
        pick = random.Random(SEED).sample(pool, min(PER_TYPE, len(pool)))
        res = [(it, new, p_of(it, new, span)) for it, new in pick]
        k_rej = sum(not r["supported"] for _, _, r in res)
        n = len(res)
        lo, hi = wilson(k_rej, n)
        summary[f"span{span}|{name}"] = {"n": n, "rejected": k_rej, "still_supported": n - k_rej,
                                         "median_p_entail": round(float(sorted(r["p_entail"] for _, _, r in res)[n // 2]), 3) if n else None}
        print(f"{name:30} {n:>4} {k_rej:>9}/{n:<5} {lo:>6.2f}-{hi:<6.2f} {n - k_rej:>14}/{n}")
        if span == 2:
            for it, new, r in res:
                examples[name].append((r["supported"], it["text"], new, r["p_entail"]))

json.dump(summary, open("results/distortion_summary.json", "w"), indent=1)
print("\n=== examples (span 2): original -> edited, and whether the checker still supported it ===")
for name, lst in examples.items():
    missed = [e for e in lst if e[0]]
    caught = [e for e in lst if not e[0]]
    for tag, sel in (("MISSED (still supported)", missed[:2]), ("caught", caught[:1])):
        for _, old, new, p in sel:
            print(f"\n[{name}] {tag}  entailment {p:.2f}\n  OLD: {old}\n  NEW: {new}")
print("\nsaved: results/distortion_summary.json (counts only)")
