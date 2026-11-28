#!/usr/bin/env python3
"""
PV-SLM: model-assisted case processing

Combines the trained models with the existing rule layer:
  1. Sentence classifier (BiomedBERT, fine-tuned on ADE-Corpus-V2) finds the sentence(s) that
     describe an adverse drug event. Each sentence gets a probability and a split-conformal
     prediction set; an "ADE / no ADE" set of size 2 means the model is unsure -> human.
  2. Extractor pulls the suspect DRUG and the adverse EFFECT wording from the narrative.
  3. The extracted effect text is matched to the demo MedDRA subset. If there is no match, the
     case is NOT guessed: it is routed with the extracted term for a coder, which is what a
     licensed MedDRA dictionary lookup would replace.
  4. Seriousness, expectedness and causality still come from the rule layer and
     causality_assessment.py; those are not what these models were trained to do.

Nothing here is validated for regulated use.
"""

import json
import os
import re
from typing import Any, Dict, List

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import torch
from transformers import AutoModelForSequenceClassification, AutoModelForTokenClassification, AutoTokenizer

from model_architecture import SplitConformalCalibrator

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "artifacts", "models")


_AFFIX = re.compile(r"^(post|pre|anti)-|-(induced|associated|related|treated|mediated|containing)$", re.I)


def clean_mentions(texts):
    """Strip '-induced', 'post-' etc. from model spans and de-duplicate case-insensitively."""
    out, seen = [], set()
    for t in texts:
        t = _AFFIX.sub("", t.strip(" ,.;:()")).strip()
        if len(t) > 1 and t.lower() not in seen:
            seen.add(t.lower())
            out.append(t)
    return out


class ModelAssistedEngine:
    # Closing rule chosen on the PubMed tune split only (max closures with zero missed ADE reports there):
    # close as "not an ADE" when the best sentence probability is below CLOSE_P.
    # strict=True also requires that no drug was extracted (fewer misses, fewer closures).
    CLOSE_P = 0.05

    def __init__(self, alpha: float = 0.05, strict: bool = False):
        self.strict = strict
        from ade_data import load
        from evaluate_ade_models import cls_probs, extract
        self._cls_probs, self._extract = cls_probs, extract
        self.tok = AutoTokenizer.from_pretrained(os.path.join(MODELS, "cls"))
        self.clf = AutoModelForSequenceClassification.from_pretrained(os.path.join(MODELS, "cls")).eval()
        self.ntok = AutoTokenizer.from_pretrained(os.path.join(MODELS, "ner"))
        self.ner = AutoModelForTokenClassification.from_pretrained(os.path.join(MODELS, "ner")).eval()
        cal = load("cls_calibration")
        p = cls_probs(self.clf, self.tok, [r["text"] for r in cal])
        self.conformal = SplitConformalCalibrator(alpha=alpha)
        self.conformal.calibrate([v if r["label"] else 1 - v for v, r in zip(p, cal)])

    def mesh(self):
        if not hasattr(self, "_mesh"):
            try:
                from mesh_normalise import Mesh
                self._mesh = Mesh()
            except FileNotFoundError:
                self._mesh = None  # run `python3 mesh_normalise.py download` to enable open MeSH coding
        return self._mesh

    def code_effect(self, effects: List[str]) -> Dict[str, Any]:
        from inference_engine import MEDDRA_SUBSET
        for eff in effects:
            low = eff.lower()
            for e in MEDDRA_SUBSET:
                if any(k in low or low in k for k in e["keywords"]):
                    return {"pt_term": e["pt_term"], "pt_code": e["pt_code"], "from_text": eff, "coded": True}
        return {"pt_term": None, "pt_code": None, "from_text": effects[0] if effects else None, "coded": False}

    def process(self, narrative: str) -> Dict[str, Any]:
        sents = [s for s in re.split(r"(?<=[.!?])\s+", narrative) if s.strip()]
        probs = self._cls_probs(self.clf, self.tok, sents)
        per_sentence = []
        for s, p in zip(sents, probs):
            pset, unsure = self.conformal.predict_set({"ADE": p, "no ADE": 1 - p})
            per_sentence.append({"sentence": s, "p_ade": round(p, 3), "set": pset, "unsure": unsure})
        ents = self._extract(self.ner, self.ntok, narrative)
        effects = clean_mentions(e["text"] for e in ents if e["type"] == "EFFECT")
        drugs = clean_mentions(e["text"] for e in ents if e["type"] == "DRUG")
        m = self.mesh()
        mesh_events = [c for c in (m.code(e, "event") for e in effects) if c] if m else []
        mesh_drugs = [c for c in (m.code(d, "drug") for d in drugs) if c] if m else []
        best = max(per_sentence, key=lambda x: x["p_ade"])
        coding = self.code_effect(effects)
        if best["p_ade"] < self.CLOSE_P and not (self.strict and drugs):
            # confidently no adverse-event sentence: close as "not an ADE" instead of sending to a human
            return {"outcome": "not_ade", "evidence_sentence": best["sentence"], "p_ade": best["p_ade"],
                    "extracted_effects": effects, "extracted_drugs": drugs, "meddra": coding,
                    "route_to_human": False, "routing_reasons": [], "sentences": per_sentence}
        reasons = []
        if not coding["coded"] and not mesh_events:
            reasons.append(f"event extracted as '{coding['from_text']}' but matched neither the demo MedDRA list nor MeSH - coder to assign term")
        if not drugs:
            reasons.append("no suspect drug extracted")
        if any(x["unsure"] for x in per_sentence):
            reasons.append("conformal set uncertain for at least one sentence")
        if best["p_ade"] < 0.5:
            reasons.append("no sentence confidently describes an adverse drug event")
        return {"outcome": "ade_review" if reasons else "ade_auto",
                "evidence_sentence": best["sentence"], "p_ade": best["p_ade"],
                "extracted_effects": effects, "extracted_drugs": drugs, "meddra": coding,
                "mesh_events": mesh_events, "mesh_drugs": mesh_drugs,
                "route_to_human": bool(reasons), "routing_reasons": reasons,
                "sentences": per_sentence}


if __name__ == "__main__":
    from data_pipeline import SYNTHETIC_CASES
    eng = ModelAssistedEngine()
    for c in SYNTHETIC_CASES:
        r = eng.process(c["raw_narrative"])
        print(c["case_id"], c["split"], "| ref:", c["gold"]["meddra_pt_term"], "| coded:", r["meddra"]["pt_term"],
              "| extracted:", r["extracted_effects"][:3], "| outcome:", r["outcome"])
