#!/usr/bin/env python3
"""
Score the open stack (open_engine.py) on the same real-world PubMed test as evaluate_realworld.py.

The closing threshold is chosen on the 30% tune split with the same pre-set rule as before:
the threshold that closes the most non-reaction reports with zero missed reaction reports on tune.
Then the 70% test split is scored once.

Output: benchmark/realworld_open.json
"""

import json
import os

from sklearn.metrics import precision_recall_fscore_support, roc_auc_score

from pubmed_realworld import load

HERE = os.path.dirname(os.path.abspath(__file__))


def main(filters=True, v2_folder=None, v3=False):
    """v2_folder: path to the unzipped VAERS 2023 data -> score the v2 model with its own calibrated
    closing threshold (benchmark/spontaneous_v2_protocol.md) instead of choosing one on the tune split."""
    from open_engine import OpenEngine
    if v3:  # benchmark/v3_protocol.md: stored v2 calibration, per-source threshold, vaccine names
        eng = OpenEngine(vaccine_aliases=True)
    else:
        eng = OpenEngine.v2(v2_folder) if v2_folder else OpenEngine.v1(filters=filters)
    source = "literature" if v3 else None
    M = eng.mesh
    items = load()
    rows = []
    for it in items:
        r = eng.process(it["title"], it["abstract"], source=source)
        rows.append({**{k: it[k] for k in ("pmid", "label", "split", "mesh_drugs", "mesh_events")}, **r})

    tune = [r for r in rows if r["split"] == "tune"]
    test = [r for r in rows if r["split"] == "test"]

    # choose closing threshold on tune
    cands = [0.5, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01]
    ok = [t for t in cands if not any(r["p_ade"] < t for r in tune if r["label"])]
    close_p = max(ok, key=lambda t: sum(r["p_ade"] < t for r in tune if not r["label"])) if ok else min(cands)
    if v2_folder:
        close_p = eng.CLOSE_P
    if v3:
        close_p = eng.SOURCE_CLOSE_P["literature"]

    def outcome(r):
        if r["p_ade"] < close_p:
            return "not_ade"
        return r["outcome"] if r["outcome"] != "not_ade" else "ade_review"

    y = [r["label"] for r in test]
    s = [r["p_ade"] for r in test]
    p, rc, f, _ = precision_recall_fscore_support(y, [v > 0.5 for v in s], average="binary", zero_division=0)
    pos = [r for r in test if r["label"]]
    tpos = [r for r in tune if r["label"]]

    def drug_hit(r, key):
        return any(M.related(d["record_ui"], g) for d in r[key] for g in r["mesh_drugs"])

    def event_hit(r):
        golds = [M.name2ui.get(g) for g in r["mesh_events"]]
        return any(e["mesh_ui"] in golds for e in r["events"])

    out = {lab: {o: sum(1 for r in test if r["label"] == lab and outcome(r) == o) for o in ("not_ade", "ade_review", "ade_auto")}
           for lab in (0, 1)}
    res = {
        "stack": "BiomedBERT fine-tuned on CC BY/CC0 PMC case reports + MeSH 2025 dictionary",
        "n_test": len(test), "n_test_positive": len(pos),
        "detection": {"auroc": round(roc_auc_score(y, s), 3), "precision": round(p, 3), "recall": round(rc, 3), "f1": round(f, 3)},
        "suspect_drug_recall": round(sum(drug_hit(r, "suspect_drugs") for r in pos) / len(pos), 3),
        "suspect_drugs_per_report": round(sum(len(r["suspect_drugs"]) for r in pos) / len(pos), 2),
        "any_drug_recall": round(sum(drug_hit(r, "all_drugs") for r in pos) / len(pos), 3),
        "event_mesh_exact": round(sum(map(event_hit, pos)) / len(pos), 3),
        "tune_split": {"suspect_drug_recall": round(sum(drug_hit(r, "suspect_drugs") for r in tpos) / len(tpos), 3),
                       "suspect_drugs_per_report": round(sum(len(r["suspect_drugs"]) for r in tpos) / len(tpos), 2),
                       "event_mesh_exact": round(sum(map(event_hit, tpos)) / len(tpos), 3)},
        "filters": filters,
        "close_threshold_chosen_on_tune": close_p,
        "outcomes_by_true_label": {"not_ade_reports": out[0], "ade_reports": out[1]},
        "routed_to_human_share": round(sum(outcome(r) == "ade_review" for r in test) / len(test), 3),
        "missed_reaction_reports": [{"pmid": r["pmid"], "p": r["p_ade"], "mesh_drugs": r["mesh_drugs"]}
                                    for r in pos if outcome(r) == "not_ade"],
    }
    name = "realworld_open_v3.json" if v3 else "realworld_open_v2.json" if v2_folder else "realworld_open.json" if filters else "realworld_open_nofilter.json"
    if v3:
        res["model"] = "v3: doc_open_v2, source=literature threshold, vaccine names (benchmark/v3_protocol.md)"
        res.pop("close_threshold_chosen_on_tune"); res["close_threshold"] = close_p
    if v2_folder:
        res["model"] = "doc_open_v2 (open data + VAERS 2023), close_p from its calibration set"
        res.pop("close_threshold_chosen_on_tune"); res["close_threshold"] = close_p
    json.dump(res, open(os.path.join(HERE, "benchmark", name), "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "missed_reaction_reports"}, indent=1))


if __name__ == "__main__":
    import sys
    v2 = sys.argv[sys.argv.index("--v2") + 1] if "--v2" in sys.argv else None
    main(filters="--no-filters" not in sys.argv, v2_folder=v2, v3="--v3" in sys.argv)
