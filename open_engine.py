#!/usr/bin/env python3
"""
pvslm open stack: no component depends on data with an unknown licence.

  report classifier  BiomedBERT (MIT) fine-tuned on CC BY / CC0 PMC case reports (train_open_model.py)
  drug + event       MeSH 2025 dictionary matching (NLM, free to use)       (mesh_normalise.find_mentions)
  uncertainty        split-conformal on the open calibration split
  suspect drug       drugs in the sentence the classifier scores highest, plus the title
  negation           events preceded by "no / without / denied / ruled out ..." are dropped

Outcome per report: not_ade (closed), ade_review (human), ade_auto (accepted).
"""

import os
import re

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from mesh_normalise import Mesh, find_mentions
from model_architecture import SplitConformalCalibrator

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "artifacts", "models", "doc_open")


NEG = re.compile(r"\b(no|not|without|denied|denies|negative for|absence of|ruled out|free of|resolution of)\b[^.;:]{0,30}$", re.I)
def event_filter(sentence, mentions, use=True):
    """Drop negated events ('without urticaria'). Indication/history and drug-class filters were tried
    and rejected: on the tune split they lowered suspect-drug recall 0.93 -> 0.78 and event coding 0.81 -> 0.78."""
    if not use:
        return mentions
    keep = []
    for mnt in mentions:
        before = sentence[max(0, mnt["start"] - 60):mnt["start"]]
        if NEG.search(before):
            continue
        keep.append(mnt)
    return keep


def split_sentences(text):
    return [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text) if s.strip()]


class OpenEngine:
    CLOSE_P = 0.01  # chosen on the PubMed tune split: most closures with zero missed reaction reports

    def __init__(self, alpha=0.05, close_p=None, max_len=256, filters=True):
        self.filters = filters
        self.tok = AutoTokenizer.from_pretrained(MODEL)
        self.clf = AutoModelForSequenceClassification.from_pretrained(MODEL).eval()
        self.max_len = max_len
        self.mesh = Mesh()
        if close_p is not None:
            self.CLOSE_P = close_p
        from open_data import load
        cal = load("calibration")
        p = self.probs([r["text"] for r in cal])
        self.conformal = SplitConformalCalibrator(alpha=alpha)
        self.conformal.calibrate([v if r["label"] else 1 - v for v, r in zip(p, cal)])

    @torch.no_grad()
    def probs(self, texts, bs=16):
        out = []
        for i in range(0, len(texts), bs):
            enc = self.tok(texts[i:i + bs], truncation=True, max_length=self.max_len, padding=True, return_tensors="pt")
            out += torch.softmax(self.clf(**enc).logits, -1)[:, 1].tolist()
        return out

    def process(self, title, abstract):
        text = (title.rstrip(".") + ". " + abstract).strip()
        p_doc = self.probs([text])[0]
        pset, unsure = self.conformal.predict_set({"ADE": p_doc, "no ADE": 1 - p_doc})
        sents = [title] + split_sentences(abstract)
        sp = self.probs(sents)
        ranked = sorted(range(len(sents)), key=lambda i: -sp[i])
        drugs_by = [find_mentions(self.mesh, s, "drug") for s in sents]
        events_by = [find_mentions(self.mesh, s, "event") for s in sents]
        if self.filters:
            events_by = [event_filter(s, ev) for s, ev in zip(sents, events_by)]
        top = next((i for i in ranked if drugs_by[i]), ranked[0])
        suspect = {d["mesh_ui"]: d for d in drugs_by[top] + drugs_by[0]}
        events = {e["mesh_ui"]: e for e in events_by[top] + events_by[0]}
        base = {"p_ade": round(p_doc, 3), "conformal_set": pset, "evidence_sentence": sents[top],
                "suspect_drugs": list(suspect.values()), "events": list(events.values()),
                "all_drugs": list({d["mesh_ui"]: d for x in drugs_by for d in x}.values())}
        if p_doc < self.CLOSE_P:
            return {"outcome": "not_ade", "reasons": [], **base}
        reasons = []
        if unsure:
            reasons.append("conformal set contains both labels")
        if p_doc < 0.5:
            reasons.append("report scored below 0.5 but above the closing threshold")
        if not suspect:
            reasons.append("no suspect drug found in MeSH")
        if not events:
            reasons.append("no event found in MeSH - coder to assign term")
        return {"outcome": "ade_review" if reasons else "ade_auto", "reasons": reasons, **base}
