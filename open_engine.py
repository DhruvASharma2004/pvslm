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

# The tested v2 weights are published on Hugging Face, so the default engine works without retraining.
HUB_REPO = "DhruvASharma2004/pvslm-classifier"
HUB_REVISION = "main"
WEIGHTS_SHA256 = "1c69295a820e543ed8e6f5a314cb38533c90207c4ee62cbf8323059b9e7b23f0"


def fetch_weights(folder=MODEL):
    """Download the published v2 weights into `folder` if they are not there, and check they are the tested ones."""
    weights = os.path.join(folder, "model.safetensors")
    if not os.path.exists(weights):
        from huggingface_hub import snapshot_download
        snapshot_download(HUB_REPO, revision=HUB_REVISION, local_dir=folder,
                          allow_patterns=["config.json", "model.safetensors", "tokenizer.json",
                                          "tokenizer_config.json", "calibration.json", "training.json"])
    import hashlib
    h = hashlib.sha256()
    with open(weights, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    if h.hexdigest() != WEIGHTS_SHA256:
        print("warning: these weights are not the ones tested in benchmark/REPORT.md (sha256 differs)")
    return folder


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


THRESHOLD_CANDIDATES = [0.5, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001]


def zero_miss_threshold(scores, labels):
    """Largest candidate that closes no reaction report; 0.001 if none qualifies."""
    ok = [t for t in THRESHOLD_CANDIDATES if not any(v < t and lab for v, lab in zip(scores, labels))]
    return max(ok) if ok else 0.001


class OpenEngine:
    CLOSE_P = 0.01  # chosen on the PubMed tune split: most closures with zero missed reaction reports

    def __init__(self, alpha=0.05, close_p=None, max_len=256, filters=True, model=MODEL, calibration_rows=None,
                 vaccine_aliases=True, literature_close_p=None, spontaneous_close_p=None):
        """Default (v3.1): the v2 classifier (open PMC case reports + VAERS 2023), its stored calibration scores
        and closing threshold (artifacts/models/doc_open_v2/calibration.json), plus vaccine names
        (vaccine_aliases.json). Pass the report's structured product names to process(products=...).
        OpenEngine(vaccine_aliases=False) is v2 as first shipped.
        OpenEngine.v1() is the earlier case-report-only model. Pass calibration_rows to recalibrate from text."""
        self.filters = filters
        if model == MODEL:
            fetch_weights(model)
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
        # v3: a closing threshold per report source (benchmark/v3_protocol.md). source=None keeps CLOSE_P.
        self.SOURCE_CLOSE_P = {}
        if model != MODEL_V1 and calibration_rows is None and os.path.exists(stored):
            n_vaers = len(json.load(open(os.path.join(HERE, "benchmark", "vaers_train_v2.json")))["calibration"])
            n_lit = len(p) - n_vaers
            for name, part in (("literature", slice(0, n_lit)), ("spontaneous", slice(n_lit, None))):
                self.SOURCE_CLOSE_P[name] = zero_miss_threshold(p[part], [r["label"] for r in cal[part]])
        if literature_close_p is not None:
            self.SOURCE_CLOSE_P["literature"] = literature_close_p
        if spontaneous_close_p is not None:
            self.SOURCE_CLOSE_P["spontaneous"] = spontaneous_close_p
        if vaccine_aliases:
            a = json.load(open(os.path.join(HERE, "vaccine_aliases.json")))["aliases"]
            for k, ui in a.items():
                if ui not in self.mesh.terms.setdefault(k, []):
                    self.mesh.terms[k].append(ui)
        self.conformal = SplitConformalCalibrator(alpha=alpha)
        self.conformal.calibrate([v if r["label"] else 1 - v for v, r in zip(p, cal)])

    @classmethod
    def v1(cls, **kw):
        """The earlier open classifier: PMC case reports only, closing threshold 0.01. Fails on spontaneous reports."""
        return cls(model=MODEL_V1, close_p=0.01, vaccine_aliases=False, **kw)

    @classmethod
    def v2(cls, vaers_2023_folder, **kw):
        """v2 classifier (open data + VAERS 2023), its combined calibration set and its closing threshold."""
        import json
        from train_spontaneous import OUT, rows
        close_p = json.load(open(os.path.join(OUT, "calibration.json")))["close_p"]
        return cls(model=OUT, calibration_rows=rows(vaers_2023_folder, "calibration"), close_p=close_p,
                   vaccine_aliases=kw.pop("vaccine_aliases", False), **kw)

    @torch.no_grad()
    def probs(self, texts, bs=16):
        out = []
        for i in range(0, len(texts), bs):
            enc = self.tok(texts[i:i + bs], truncation=True, max_length=self.max_len, padding=True, return_tensors="pt")
            out += torch.softmax(self.clf(**enc).logits, -1)[:, 1].tolist()
        return out

    def process(self, title, abstract, source=None, products=None):
        """source: "literature" (published case report), "spontaneous" (patient, clinician or manufacturer
        report) or None (strictest threshold). products: the report's structured suspect-product names, if any;
        each is coded to MeSH and added to the suspect drugs."""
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
        text_suspect = {d["mesh_ui"]: d for d in drugs_by[top] + drugs_by[0]}
        coded = [dict(d, from_product_field=True) for name in (products or []) for d in find_mentions(self.mesh, name, "drug")]
        suspect = {**{d["mesh_ui"]: d for d in coded}, **text_suspect}
        events = {e["mesh_ui"]: e for e in events_by[top] + events_by[0]}
        base = {"p_ade": round(p_doc, 3), "conformal_set": pset, "evidence_sentence": sents[top],
                "suspect_drugs": list(suspect.values()), "suspect_drugs_text_only": list(text_suspect.values()),
                "events": list(events.values()),
                "all_drugs": list({d["mesh_ui"]: d for x in drugs_by for d in x}.values())}
        if p_doc < self.SOURCE_CLOSE_P.get(source, self.CLOSE_P):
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
