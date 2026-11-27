#!/usr/bin/env python3
"""
PV-SLM: honest evaluation of the trained models

On the held-out TEST split of ADE-Corpus-V2 (sentences never seen in training or calibration):
  1. ADE sentence classifier: precision, recall, F1, AUROC, compared with the keyword baseline.
  2. Split-conformal routing: calibrated on the CALIBRATION split only; reports coverage on test,
     the share of sentences routed to a human, and accuracy on the sentences left to the model.
  3. Drug / effect extraction: entity-level precision, recall and F1 (seqeval, strict BIO).
  4. Qualitative run on the synthetic case narratives, including the three held-out cases the
     keyword baseline could not code.
Writes artifacts/models/ade_model_evaluation.json.
"""

import json
import os
import re

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import torch
from seqeval.metrics import classification_report, f1_score, precision_score, recall_score
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoModelForTokenClassification, AutoTokenizer

from ade_data import load
from model_architecture import SplitConformalCalibrator
from train_ade_models import NER_LABELS, batches, encode

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "artifacts", "models")


@torch.no_grad()
def cls_probs(model, tok, texts, bs=64):
    items = encode("cls", [{"text": t, "label": 0} for t in texts], tok, 128)
    probs = [None] * len(items)
    for ch, ids, am, _ in batches(items, bs, shuffle=False):
        p = torch.softmax(model(input_ids=ids, attention_mask=am).logits, -1)[:, 1].tolist()
        for i, v in zip(ch, p):
            probs[i] = v
    return probs


@torch.no_grad()
def ner_predict(model, tok, rows, bs=64):
    items = encode("ner", rows, tok, 128)
    gold, pred = [None] * len(items), [None] * len(items)
    for ch, ids, am, lab in batches(items, bs, shuffle=False):
        out = model(input_ids=ids, attention_mask=am).logits.argmax(-1)
        for k, i in enumerate(ch):
            g = [NER_LABELS[x] for x in lab[k].tolist() if x != -100]
            pr = [NER_LABELS[p] for p, x in zip(out[k].tolist(), lab[k].tolist()) if x != -100]
            gold[i], pred[i] = g, pr
    return gold, pred


@torch.no_grad()
def extract(model, tok, text):
    enc = tok(text, return_offsets_mapping=True, truncation=True, max_length=256, return_tensors="pt")
    off = enc.pop("offset_mapping")[0].tolist()
    tags = model(**enc).logits.argmax(-1)[0].tolist()
    ents, cur = [], None
    for (s, e), t in zip(off, tags):
        lab = NER_LABELS[t]
        if s == e or lab == "O":
            cur = None
            continue
        kind = lab[2:]
        if lab.startswith("B-") or cur is None or cur["type"] != kind:
            cur = {"type": kind, "start": s, "end": e}
            ents.append(cur)
        else:
            cur["end"] = e
    # Snap each span to whole words so a wordpiece fragment ("lis") becomes the full word.
    out = []
    for x in ents:
        s0, e0 = x["start"], x["end"]
        while s0 > 0 and (text[s0 - 1].isalnum() or text[s0 - 1] == "-"):
            s0 -= 1
        while e0 < len(text) and (text[e0].isalnum() or text[e0] == "-"):
            e0 += 1
        out.append({"type": x["type"], "text": text[s0:e0]})
    return out


def keyword_baseline(text):
    from inference_engine import MEDDRA_SUBSET
    t = text.lower()
    return int(any(k in t for e in MEDDRA_SUBSET for k in e["keywords"]))


def main():
    torch.set_num_threads(os.cpu_count() or 2)
    report = {}

    # ---- 1-2. classifier + conformal ----
    tok = AutoTokenizer.from_pretrained(os.path.join(MODELS, "cls"))
    clf = AutoModelForSequenceClassification.from_pretrained(os.path.join(MODELS, "cls")).eval()
    test, cal = load("cls_test"), load("cls_calibration")
    y = [r["label"] for r in test]
    p = cls_probs(clf, tok, [r["text"] for r in test])
    yhat = [int(v >= 0.5) for v in p]
    pr, rc, f1, _ = precision_recall_fscore_support(y, yhat, average="binary")
    kb = [keyword_baseline(r["text"]) for r in test]
    kpr, krc, kf1, _ = precision_recall_fscore_support(y, kb, average="binary", zero_division=0)
    report["ade_sentence_classifier"] = {
        "test_sentences": len(test), "test_positive": sum(y),
        "model": {"precision": round(pr, 3), "recall": round(rc, 3), "f1": round(f1, 3),
                  "auroc": round(roc_auc_score(y, p), 3)},
        "keyword_baseline": {"precision": round(kpr, 3), "recall": round(krc, 3), "f1": round(kf1, 3),
                             "note": "the 6-term keyword list from inference_engine.py"},
    }
    pc = cls_probs(clf, tok, [r["text"] for r in cal])
    true_p_cal = [v if r["label"] == 1 else 1 - v for v, r in zip(pc, cal)]
    conf = {}
    for alpha in (0.05, 0.10):
        c = SplitConformalCalibrator(alpha=alpha)
        q = c.calibrate(true_p_cal)
        covered = routed = auto_correct = auto_n = 0
        for v, yy in zip(p, y):
            s, review = c.predict_set({"ADE": v, "no ADE": 1 - v})
            truth = "ADE" if yy else "no ADE"
            covered += truth in s
            if review:
                routed += 1
            else:
                auto_n += 1
                auto_correct += s[0] == truth
        conf[f"target_coverage_{int((1-alpha)*100)}pct"] = {
            "q_hat": round(q, 4), "empirical_coverage": round(covered / len(y), 3),
            "routed_to_human_pct": round(100 * routed / len(y), 1),
            "accuracy_on_auto_handled": round(auto_correct / max(auto_n, 1), 3)}
    report["conformal_routing"] = conf

    # ---- 3. extraction ----
    ntok = AutoTokenizer.from_pretrained(os.path.join(MODELS, "ner"))
    ner = AutoModelForTokenClassification.from_pretrained(os.path.join(MODELS, "ner")).eval()
    nt = load("ner_test")
    g, pr_ = ner_predict(ner, ntok, nt)
    report["drug_effect_extraction"] = {
        "test_sentences": len(nt),
        "precision": round(precision_score(g, pr_), 3), "recall": round(recall_score(g, pr_), 3),
        "f1": round(f1_score(g, pr_), 3),
        "per_type": {k: {m: round(v, 3) for m, v in d.items() if m != "support"} | {"support": d["support"]}
                     for k, d in classification_report(g, pr_, output_dict=True).items() if k in ("DRUG", "EFFECT")}}

    # ---- 4. synthetic narratives ----
    from data_pipeline import SYNTHETIC_CASES
    from novel_drug_cases import STRUCTURED_CASES
    cases = [(c["case_id"], c["split"], c["raw_narrative"], c["gold"]["meddra_pt_term"]) for c in SYNTHETIC_CASES]
    cases += [(c["case_id"], "novel", c["narrative"], c["coded_event_pt"]) for c in STRUCTURED_CASES]
    qual = []
    for cid, split, text, ref_pt in cases:
        sents = [s for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
        probs = cls_probs(clf, tok, sents)
        best = max(range(len(sents)), key=lambda i: probs[i])
        ents = extract(ner, ntok, text)
        qual.append({"case_id": cid, "split": split, "reference_event": ref_pt,
                     "most_ade_like_sentence": sents[best], "ade_probability": round(probs[best], 3),
                     "extracted_effects": sorted({e["text"] for e in ents if e["type"] == "EFFECT"}),
                     "extracted_drugs": sorted({e["text"] for e in ents if e["type"] == "DRUG"})})
    report["synthetic_narratives"] = qual

    path = os.path.join(MODELS, "ade_model_evaluation.json")
    with open(path, "w") as fh:
        json.dump(report, fh, indent=2, default=int)
    print(json.dumps({k: v for k, v in report.items() if k != "synthetic_narratives"}, indent=2, default=int))
    for q in qual:
        print(f"{q['case_id']:8} {q['split']:8} ref={q['reference_event'][:30]:30} p={q['ade_probability']:.2f} "
              f"effects={q['extracted_effects']} drugs={q['extracted_drugs']}")


if __name__ == "__main__":
    main()
