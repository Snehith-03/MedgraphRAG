"""Citation-support checker (C4 part 2). Local, no LLM calls.

For each evidence sentence: (1) does it cite at all, (2) are the cited passage numbers real,
(3) does a small NLI model judge the cited passage(s) to ENTAIL the sentence?
NLI = premise (the cited text) vs hypothesis (the sentence) -> entailment / neutral / contradiction.
"""
import re

import numpy as np

MODEL = "cross-encoder/nli-deberta-v3-small"  # Apache-2.0, 0.1B params, trained on SNLI+MNLI (general domain)


class SupportChecker:
    def __init__(self, model_name: str = MODEL):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).eval()
        # label order differs between NLI models, so read it from this model's own config
        labels = {int(i): l.lower() for i, l in self.model.config.id2label.items()}
        self.entail_idx = next(i for i, l in labels.items() if l == "entailment")

    def entail_prob(self, premises: list[str], hypotheses: list[str], batch=16) -> np.ndarray:
        out = []
        for s in range(0, len(premises), batch):
            enc = self.tok(premises[s:s + batch], hypotheses[s:s + batch], truncation="only_first",
                           max_length=512, padding=True, return_tensors="pt")
            with self.torch.no_grad():
                p = self.torch.softmax(self.model(**enc).logits, dim=-1)[:, self.entail_idx]
            out.extend(p.tolist())
        return np.array(out)


# Abbreviations after which a full stop does NOT end a sentence ("no. 1", "vs. placebo", "et al. found").
# Bug found in EXP-006: "no. 1" was cut in half, so an exact copy of the passage scored 0.00.
_ABBREV = ("[Vv]s", "et al", "[Ff]ig", "[Aa]pprox", "[Dd]r", "i\\.e", "e\\.g")
_NOT_AFTER_ABBREV = "".join(rf"(?<!\b{a}\.)" for a in _ABBREV)
# "no." is an abbreviation only before a digit ("no. 1"); "...yes or no. The next..." is a real sentence end.
_NOT_AFTER_NO = r"(?<!\b[Nn]o\.)"
# Split after . ! ? when (a) spaces + a capital / opening bracket follow, (b) spaces + a digit follow,
# or (c) with no space at all, right before an ALL-CAPS section label such as "relevant.AIM:"
# (a PubMed section heading glued onto the previous sentence).
_SPLIT = re.compile(
    rf"(?<=[.!?])(?:{_NOT_AFTER_ABBREV}\s+(?=[A-Z(\[])"
    rf"|{_NOT_AFTER_ABBREV}{_NOT_AFTER_NO}\s+(?=[0-9])"
    rf"|(?=[A-Z]{{2,}}[A-Z ]*:))")


def split_sentences(text: str) -> list[str]:
    parts = _SPLIT.split(text.strip())
    return [p for p in parts if p]


def windows(passage: str, span: int = 2) -> list[str]:
    """Candidate premises from one passage: every sentence, plus every run of up to `span` neighbouring sentences.
    NLI models are trained on short premises, so a whole multi-sentence passage is out of distribution.
    span=2 is the default used for EXP-004..006; span=3 is only tested, not adopted (see EXPERIMENTS.md)."""
    s = split_sentences(passage) or [passage]
    out = list(s)
    for n in range(2, span + 1):
        out += [" ".join(s[i:i + n]) for i in range(len(s) - n + 1)]
    return out


def check_evidence(checker, evidence: list[dict], passages: list[str], threshold=0.5,
                   premise="window", span: int = 2) -> list[dict]:
    """One result per evidence sentence.
    premise='window': best entailment over sentence windows of the cited passages (default).
    premise='passage': the cited passages joined whole (kept to show why this was replaced)."""
    res, prem, hyp, owner = [], [], [], []
    for i, ev in enumerate(evidence):
        valid = [c for c in ev["cites"] if 1 <= c <= len(passages)]
        r = {"text": ev["text"], "cites": ev["cites"], "has_citation": bool(ev["cites"]),
             "citations_valid": bool(ev["cites"]) and len(valid) == len(ev["cites"]), "p_entail": None,
             "supported": False, "best_premise": None}
        res.append(r)
        if not valid:
            continue
        cands = ([w for c in sorted(set(valid)) for w in windows(passages[c - 1], span)] if premise == "window"
                 else [" ".join(passages[c - 1] for c in sorted(set(valid)))])
        for w in cands:
            prem.append(w)
            hyp.append(ev["text"])
            owner.append(i)
    if prem:
        for i, w, p in zip(owner, prem, checker.entail_prob(prem, hyp)):
            if res[i]["p_entail"] is None or p > res[i]["p_entail"]:
                res[i]["p_entail"], res[i]["best_premise"] = float(p), w
        for r in res:
            if r["p_entail"] is not None:
                r["supported"] = r["p_entail"] >= threshold and r["citations_valid"]
    return res
