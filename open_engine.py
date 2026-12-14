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

import json
import os
import re

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from mesh_normalise import Mesh, find_mentions
from model_architecture import SplitConformalCalibrator

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_V1 = os.path.join(HERE, "artifacts", "models", "doc_open")      # PMC case reports only
MODEL = os.path.join(HERE, "artifacts", "models", "doc_open_v2")      # default: + VAERS 2023 spontaneous reports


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

    def __init__(self, alpha=0.05, close_p=None, max_len=256, filters=True, model=MODEL, calibration_rows=None):
        """Default: the v2 classifier (open PMC case reports + VAERS 2023), its stored calibration scores and its
        closing threshold (artifacts/models/doc_open_v2/calibration.json, written by train_spontaneous.py).
        OpenEngine.v1() is the earlier case-report-only model. Pass calibration_rows to recalibrate from text."""
        self.filters = filters
        self.tok = AutoTokenizer.from_pretrained(model)
        self.clf = AutoModelForSequenceClassification.from_pretrained(model).eval()
        self.max_len = max_len
        self.mesh = Mesh()
        stored = os.path.join(model, "calibration.json")
        if calibration_rows is None and model != MODEL_V1 and os.path.exists(stored):
            c = json.load(open(stored))
            cal = [{"label": lab} for _, lab in c["scores"]]
            p = [v for v, _ in c["scores"]]
            self.CLOSE_P = c["close_p"]
        else:
            from open_data import load
            cal = calibration_rows if calibration_rows is not None else load("calibration")
            p = self.probs([r["text"] for r in cal])
        if close_p is not None:
            self.CLOSE_P = close_p
        self.calibration_rows, self.calibration_scores = cal, p
        self.conformal = SplitConformalCalibrator(alpha=alpha)
        self.conformal.calibrate([v if r["label"] else 1 - v for v, r in zip(p, cal)])

    @classmethod
    def v1(cls, **kw):
        """The earlier open classifier: PMC case reports only, closing threshold 0.01. Fails on spontaneous reports."""
        return cls(model=MODEL_V1, close_p=0.01, **kw)

    @classmethod
    def v2(cls, vaers_2023_folder, **kw):
        """v2 classifier (open data + VAERS 2023), its combined calibration set and its closing threshold."""
        import json
        from train_spontaneous import OUT, rows
        close_p = json.load(open(os.path.join(OUT, "calibration.json")))["close_p"]
        return cls(model=OUT, calibration_rows=rows(vaers_2023_folder, "calibration"), close_p=close_p, **kw)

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
