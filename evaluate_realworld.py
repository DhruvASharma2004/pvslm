#!/usr/bin/env python3
"""
Evaluate the trained models on real published case reports (see pubmed_realworld.py).

Measures
1. Document-level ADE detection: is this case report about a drug-induced event?
   - "sentence max": the deployed rule, report score = highest sentence probability.
   - "document model": a 4-feature logistic regression on top of the trained models,
     fitted ONLY on the 30% tune split and scored on the 70% test split.
2. Suspect-drug recall: on positive reports, did the extractor find a drug that NLM indexed
   as "/adverse effects"? Case-insensitive match; drug-class headings ("Anesthetics, Local")
   cannot match a drug name, so recall is computed per report (any indexed drug found).
3. Event recall (lenient): an extracted effect shares a content word (first 5 letters)
   with an indexed "/chemically induced" heading. Wording differs between authors and MeSH,
   so this is an approximation and is labelled as such.

Output: benchmark/realworld.json
"""

import json
import math
import os
import re

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score

from pubmed_realworld import load

HERE = os.path.dirname(os.path.abspath(__file__))
STOP = {"induced", "disease", "diseases", "syndrome", "disorder", "disorders", "acute", "chronic", "drug",
        "related", "reaction", "reactions", "with", "and", "the", "of", "abnormalities", "injury"}


def words(s):
    return {w[:5] for w in re.findall(r"[a-z]{4,}", s.lower()) if w not in STOP}


def leakage_check(items):
    from ade_data import load as load_ade
    train = set()
    for split in ("cls_train", "cls_calibration", "cls_test"):
        train |= {r["text"].strip().lower() for r in load_ade(split)}
    hits = 0
    for it in items:
        for s in re.split(r"(?<=[.!?])\s+", it["abstract"]):
            if s.strip().lower() in train:
                hits += 1
    return hits


def features(doc):
    ps = sorted(doc["p"], reverse=True)
    top2 = sum(ps[:2]) / min(2, len(ps))
    return [ps[0], top2, sum(p > 0.5 for p in ps) / len(ps), 1.0 if (doc["drugs"] and doc["effects"]) else 0.0]


def prf(y, yhat):
    p, r, f, _ = precision_recall_fscore_support(y, yhat, average="binary", zero_division=0)
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(f, 3)}


def main():
    from model_engine import ModelAssistedEngine
    items = load()
    leaks = leakage_check(items)
    eng = ModelAssistedEngine()
    docs = []
    for it in items:
        text = (it["title"].rstrip(".") + ". " + it["abstract"]).strip()
        r = eng.process(text)
        docs.append({"pmid": it["pmid"], "label": it["label"], "split": it["split"], "outcome": r["outcome"],
                     "mesh_coded_drugs": [c["mesh_ui"] for c in r.get("mesh_drugs", [])],
                     "mesh_coded_drug_records": [eng.mesh().lookup(x, "drug") for x in r["extracted_drugs"]] if eng.mesh() else [],
                     "mesh_coded_events": [c["mesh_ui"] for c in r.get("mesh_events", [])],
                     "p": [s["p_ade"] for s in r["sentences"]], "drugs": r["extracted_drugs"],
                     "effects": r["extracted_effects"], "route": r["route_to_human"],
                     "mesh_drugs": it["mesh_drugs"], "mesh_events": it["mesh_events"]})

    tune = [d for d in docs if d["split"] == "tune"]
    test = [d for d in docs if d["split"] == "test"]
    y = [d["label"] for d in test]

    smax = [max(d["p"]) for d in test]
    lr = LogisticRegression(C=1.0, max_iter=1000).fit([features(d) for d in tune], [d["label"] for d in tune])
    sdoc = list(lr.predict_proba([features(d) for d in test])[:, 1])

    def drug_hit(d):
        ex = [e.lower() for e in d["drugs"]]
        for m in d["mesh_drugs"]:
            ml = m.lower().split(",")[0]
            for w in [ml] + ml.split():
                if len(w) >= 5 and any(w in e or (len(e) >= 5 and e in w) for e in ex):
                    return True
        return False

    def event_hit(d):
        ev = set().union(*[words(m) for m in d["mesh_events"]]) if d["mesh_events"] else set()
        return any(words(e) & ev for e in d["effects"])

    pos = [d for d in test if d["label"] == 1]
    M = eng.mesh()

    def mesh_drug_hit(d):
        recs = [u for u in d["mesh_coded_drug_records"] if u]
        return any(M.related(u, g) for u in recs for g in d["mesh_drugs"])

    def mesh_event(d, mode):
        golds = [M.name2ui.get(g) for g in d["mesh_events"]]
        golds = [g for g in golds if g]
        for u in d["mesh_coded_events"]:
            for g in golds:
                if u == g:
                    return True
                if mode == "related":
                    gt, ut = M.trees(g), M.trees(u)
                    if any(a.startswith(b + ".") or b.startswith(a + ".") for a in ut for b in gt):
                        return True
        return False

    def closing(S, t, strict):
        c = lambda x: max(x["p"]) < t and not (strict and x["drugs"])
        P = [x for x in S if x["label"]]; N = [x for x in S if not x["label"]]
        return {"missed_ade": f"{sum(map(c, P))}/{len(P)}", "non_ade_closed": f"{sum(map(c, N))}/{len(N)}"}

    closing_rules = {f"{'strict' if st else 'default'} p<{t}": {"tune": closing(tune, t, st), "test": closing(test, t, st)}
                     for st in (False, True) for t in (0.5, 0.2, 0.05)}
    outcomes = {lab: {o: sum(1 for d in test if d["label"] == lab and d["outcome"] == o)
                      for o in ("not_ade", "ade_review", "ade_auto")} for lab in (0, 1)}
    res = {
        "data": "PubMed case reports 2021-2024, labels from NLM MeSH indexing",
        "n_test": len(test), "n_test_positive": len(pos), "n_tune": len(tune),
        "training_sentence_overlap": leaks,
        "detection_sentence_max": {"auroc": round(roc_auc_score(y, smax), 3), **prf(y, [s > 0.5 for s in smax])},
        "detection_document_model": {"auroc": round(roc_auc_score(y, sdoc), 3), **prf(y, [s > 0.5 for s in sdoc]),
                                     "features": ["max sentence p", "mean of top-2 p", "share of sentences p>0.5",
                                                  "drug and effect both extracted"],
                                     "coefficients": [round(c, 3) for c in lr.coef_[0]]},
        "suspect_drug_recall": round(sum(map(drug_hit, pos)) / len(pos), 3),
        "event_recall_lenient": round(sum(map(event_hit, pos)) / len(pos), 3),
        "suspect_drug_recall_mesh": round(sum(map(mesh_drug_hit, pos)) / len(pos), 3),
        "event_mesh_exact": round(sum(mesh_event(d, "exact") for d in pos) / len(pos), 3),
        "event_mesh_related": round(sum(mesh_event(d, "related") for d in pos) / len(pos), 3),
        "outcomes_by_true_label": {"not_ade_reports": outcomes[0], "ade_reports": outcomes[1]},
        "closing_rules": closing_rules,
        "closing_rule_selected": "default p<0.05 (zero missed ADE on tune, most closures)",
        "routed_to_human_share": round(sum(d["route"] for d in test) / len(test), 3),
        "mesh_release": M.year,
        "misses_examples": [{"pmid": d["pmid"], "mesh_drugs": d["mesh_drugs"], "extracted_drugs": d["drugs"][:5]}
                            for d in pos if not mesh_drug_hit(d)][:10],
    }
    json.dump(res, open(os.path.join(HERE, "benchmark", "realworld.json"), "w"), indent=1)
    json.dump(docs, open(os.path.join(HERE, "data", "realworld_outputs.json"), "w"))
    print(json.dumps({k: v for k, v in res.items() if k != "misses_examples"}, indent=1))


if __name__ == "__main__":
    main()
