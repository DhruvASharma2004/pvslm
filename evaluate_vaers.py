#!/usr/bin/env python3
"""
Spontaneous-report test on VAERS 2023, following benchmark/vaers_protocol.md (written before any run).

  python3 evaluate_vaers.py build  /path/to/2023VAERSData   # sample IDs -> benchmark/vaers_testset.json
  python3 evaluate_vaers.py run    /path/to/2023VAERSData   # score -> benchmark/vaers.json

v2 model (benchmark/spontaneous_v2_protocol.md):
  python3 evaluate_vaers.py run-v2   2023VAERSData                 # same 750 reports -> benchmark/vaers_v2_2023.json
  python3 evaluate_vaers.py build-2024 2024VAERSData               # -> benchmark/vaers_testset_2024.json (seed 2028)
  python3 evaluate_vaers.py run-2024 2024VAERSData 2023VAERSData   # v1 and v2 -> benchmark/vaers_2024.json

The raw VAERS files are not redistributed: download 2023VAERSData.zip from vaers.hhs.gov and unzip it.
"""

import csv
import hashlib
import json
import os
import random
import re
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROTOCOL = os.path.join(HERE, "benchmark", "vaers_protocol.md")
TESTSET = os.path.join(HERE, "benchmark", "vaers_testset.json")
OUT = os.path.join(HERE, "benchmark", "vaers.json")

NONEVENT = re.compile(r"product|administ|dose|medication error|vaccination error|schedule|exposure|off label|syringe|"
                      r"device|immunisation|interchange|incomplete course|wrong patient|expir|storage|temperature|"
                      r"formulation|dispensing|circumstance|transcription", re.I)
LABTEST = re.compile(r"\btest\b", re.I)
SERIOUS_COLS = ("DIED", "L_THREAT", "HOSPITAL", "X_STAY", "DISABLE", "BIRTH_DEFECT")
VACCINES_TREE = "D20.215.894"

csv.field_size_limit(10 ** 8)


def read(folder):
    year = next(f[:4] for f in os.listdir(folder) if f.endswith("VAERSDATA.csv"))

    def rows(name):
        with open(os.path.join(folder, f"{year}{name}.csv"), encoding="latin-1", newline="") as fh:
            yield from csv.DictReader(fh)
    data = {r["VAERS_ID"].lstrip("0"): r for r in rows("VAERSDATA")}
    pts, vax = {}, {}
    for r in rows("VAERSSYMPTOMS"):
        i = r["VAERS_ID"].lstrip("0")
        pts.setdefault(i, set()).update(r[f"SYMPTOM{k}"] for k in range(1, 6) if r[f"SYMPTOM{k}"])
    for r in rows("VAERSVAX"):
        vax.setdefault(r["VAERS_ID"].lstrip("0"), []).append(r["VAX_TYPE"])
    return data, pts, vax


def label(terms):
    if "No adverse event" in terms:
        return 0 if all(NONEVENT.search(t) for t in terms if t != "No adverse event") else None
    return 1 if any(not NONEVENT.search(t) and not LABTEST.search(t) for t in terms) else None


def build(folder, seed=2026, path=TESTSET):
    data, pts, _ = read(folder)
    pos, neg = [], []
    for i, r in data.items():
        terms = pts.get(i)
        if not terms or len(r["SYMPTOM_TEXT"].strip()) < 50:
            continue
        lab = label(terms)
        if lab == 1:
            pos.append(i)
        elif lab == 0:
            neg.append(i)
    rng = random.Random(seed)
    pos, neg = sorted(pos, key=int), sorted(neg, key=int)
    chosen = [(i, 1) for i in rng.sample(pos, 500)] + [(i, 0) for i in rng.sample(neg, 250)]
    json.dump({"protocol_sha256": sha(PROTOCOL), "eligible_positive": len(pos), "eligible_negative": len(neg),
               "items": [{"vaers_id": i, "label": lab} for i, lab in chosen]}, open(path, "w"), indent=1)
    print(f"eligible: {len(pos)} reaction, {len(neg)} not a reaction; sampled 500 + 250")


def read_vax_names(folder):
    year = read_year(folder)
    out = {}
    with open(os.path.join(folder, f"{year}VAERSVAX.csv"), encoding="latin-1", newline="") as fh:
        for r in csv.DictReader(fh):
            out.setdefault(r["VAERS_ID"].lstrip("0"), []).append(r["VAX_NAME"])
    return out


def read_year(folder):
    return next(f[:4] for f in os.listdir(folder) if f.endswith("VAERSDATA.csv"))


def rows_public(rows):
    keys = ("vaers_id", "label", "p_ade", "outcome", "covid", "manufacturer_report", "suspect_vaccine", "event_hit",
            "gold_serious", "pred_serious", "pred_serious_v2")
    return [{k: x[k] for k in keys} for x in rows]


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def run(folder, engine=None, testset=TESTSET, out_path=OUT, label_engine="OpenEngine() as shipped: close_p 0.01, alpha 0.05, filters on", source=None, use_products=False):
    from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
    from inference_engine import RuleBasedBaseline
    from mesh_normalise import norm
    from open_engine import OpenEngine
    from seriousness_v2 import seriousness as seriousness_v2

    data, pts, vax = read(folder)
    names = read_vax_names(folder) if use_products else {}
    ts = json.load(open(testset))
    eng, rules = engine or OpenEngine.v1(), RuleBasedBaseline()
    M = eng.mesh

    def is_vaccine(ui):
        return any(t.startswith(VACCINES_TREE) for u in M.expand(ui) for t in M.trees(u))

    def gold_headings(terms):
        out = set()
        for t in terms:
            for cand in dict.fromkeys([t, t.replace("oe", "e").replace("ae", "e")]):
                for ui in M.terms.get(norm(cand), []):
                    if M._branch_ok(ui, "event"):
                        main = ui if ui.startswith("D") else (M.desc[ui].get("maps_to") or [ui])[0]
                        out.add(main)
        return out

    rows = []
    for n, it in enumerate(ts["items"], 1):
        r = data[it["vaers_id"]]
        res = eng.process("", r["SYMPTOM_TEXT"], source=source, products=names.get(it["vaers_id"]))
        terms = sorted(pts[it["vaers_id"]])
        gold = gold_headings(terms)
        rows.append({
            "vaers_id": it["vaers_id"], "label": it["label"], "outcome": res["outcome"], "p_ade": res["p_ade"],
            "covid": any(v.startswith("COVID19") for v in vax.get(it["vaers_id"], [])),
            "manufacturer_report": bool(r["SPLTTYPE"].strip()),
            "terms": terms, "gold_headings": sorted(gold),
            "suspect_vaccine": any(is_vaccine(d["record_ui"]) for d in res["suspect_drugs"]),
            "suspect_vaccine_text_only": any(is_vaccine(d["record_ui"]) for d in res.get("suspect_drugs_text_only", res["suspect_drugs"])),
            "any_vaccine": any(is_vaccine(d["record_ui"]) for d in res["all_drugs"]),
            "event_hit": bool(gold) and any(e["mesh_ui"] in gold for e in res["events"]),
            "gold_serious": any(r[c].strip() == "Y" for c in SERIOUS_COLS),
            "pred_serious": bool(rules.seriousness(r["SYMPTOM_TEXT"].lower(), None)),
            "pred_serious_v2": bool(seriousness_v2(r["SYMPTOM_TEXT"])),
            "routed": res["outcome"] == "ade_review",
        })
        if n % 50 == 0:
            print(f"{n}/{len(ts['items'])}", flush=True)

    def detection(rs):
        y, s = [x["label"] for x in rs], [x["p_ade"] for x in rs]
        pos = [x for x in rs if x["label"]]
        neg = [x for x in rs if not x["label"]]
        p, rc, f, _ = precision_recall_fscore_support(y, [v > 0.5 for v in s], average="binary", zero_division=0)
        mapp = [x for x in pos if x["gold_headings"]]
        return {"n": len(rs), "n_reaction": len(pos), "n_not_reaction": len(neg),
                "auroc": round(roc_auc_score(y, s), 3) if pos and neg else None,
                "precision": round(p, 3), "recall": round(rc, 3), "f1": round(f, 3),
                "reaction_reports_wrongly_closed": sum(x["outcome"] == "not_ade" for x in pos),
                "not_reaction_closed": sum(x["outcome"] == "not_ade" for x in neg),
                "event_coding_hit": round(sum(x["event_hit"] for x in mapp) / len(mapp), 3) if mapp else None,
                "n_with_mappable_term": len(mapp)}

    pos = [x for x in rows if x["label"]]
    mapp = [x for x in pos if x["gold_headings"]]
    gs = [x for x in pos if x["gold_serious"]]
    gn = [x for x in pos if not x["gold_serious"]]
    out = {
        "protocol_sha256": sha(PROTOCOL), "testset_protocol_sha256": ts["protocol_sha256"],
        "data": f"VAERS {read_year(folder)}, spontaneous vaccine reports; terms coded by VAERS",
        "engine": label_engine,
        "eligible": {"reaction": ts["eligible_positive"], "not_reaction": ts["eligible_negative"]},
        "overall": detection(rows),
        "routed_to_human_share": round(sum(x["routed"] for x in rows) / len(rows), 3),
        "outcomes_by_true_label": {lab: {o: sum(1 for x in rows if x["label"] == v and x["outcome"] == o)
                                          for o in ("not_ade", "ade_review", "ade_auto")}
                                   for lab, v in (("not_reaction", 0), ("reaction", 1))},
        "suspect_vaccine_found": round(sum(x["suspect_vaccine"] for x in pos) / len(pos), 3),
        **({"suspect_vaccine_found_text_only": round(sum(x["suspect_vaccine_text_only"] for x in pos) / len(pos), 3),
            "product_field_used": True} if use_products else {}),
        "any_vaccine_found": round(sum(x["any_vaccine"] for x in pos) / len(pos), 3),
        "event_coding": {"positives_with_mappable_term": len(mapp), "share_mappable": round(len(mapp) / len(pos), 3),
                         "hit": round(sum(x["event_hit"] for x in mapp) / len(mapp), 3)},
        "seriousness_rules": {"gold_serious": len(gs),
                              "sensitivity": round(sum(x["pred_serious"] for x in gs) / len(gs), 3),
                              "specificity": round(sum(not x["pred_serious"] for x in gn) / len(gn), 3)},
        "seriousness_rules_v2": {"gold_serious": len(gs),
                                 "sensitivity": round(sum(x["pred_serious_v2"] for x in gs) / len(gs), 3),
                                 "specificity": round(sum(not x["pred_serious_v2"] for x in gn) / len(gn), 3)},
        "subgroups": {"covid": detection([x for x in rows if x["covid"]]),
                      "other_vaccines": detection([x for x in rows if not x["covid"]]),
                      "manufacturer_reports": detection([x for x in rows if x["manufacturer_report"]]),
                      "direct_reports": detection([x for x in rows if not x["manufacturer_report"]])},
        "wrongly_closed_reaction_reports": [{"vaers_id": x["vaers_id"], "p_ade": x["p_ade"], "terms": x["terms"]}
                                            for x in pos if x["outcome"] == "not_ade"],
    }
    # post hoc, not in the protocol: where the scores sit, by true label and by who wrote the report
    med = lambda v: round(statistics.median(v), 3) if v else None
    out["post_hoc_median_p_ade"] = {f"{lab}_{src}": med([x["p_ade"] for x in rows if x["label"] == v and x["manufacturer_report"] == m])
                                    for lab, v in (("reaction", 1), ("not_reaction", 0))
                                    for src, m in (("manufacturer", True), ("direct", False))}
    if out_path == OUT:  # keep the published 2023 file exactly as first written
        out.pop("seriousness_rules_v2")
        out["data"] = "VAERS 2023 (files dated 2026-11-30), spontaneous vaccine reports; terms coded by VAERS"
    json.dump(out, open(out_path, "w"), indent=1)
    json.dump([{k: x[k] for k in ("vaers_id", "label", "p_ade", "outcome", "covid", "manufacturer_report",
                                  "suspect_vaccine", "event_hit", "gold_serious", "pred_serious")} for x in rows]
              if out_path == OUT else rows_public(rows),
              open(out_path.replace(".json", "_rows.json"), "w"))
    print(json.dumps({k: v for k, v in out.items() if k != "wrongly_closed_reaction_reports"}, indent=1))
    print("wrongly closed:", len(out["wrongly_closed_reaction_reports"]))


V2_PROTOCOL = os.path.join(HERE, "benchmark", "spontaneous_v2_protocol.md")
TESTSET_2024 = os.path.join(HERE, "benchmark", "vaers_testset_2024.json")


def v2_engine(folder_2023):
    from open_engine import OpenEngine
    eng = OpenEngine.v2(folder_2023)
    return eng, f"OpenEngine.v2: doc_open_v2, close_p {eng.CLOSE_P}, alpha 0.05, filters on"


def run_v2(folder_2023):
    eng, lab = v2_engine(folder_2023)
    run(folder_2023, eng, TESTSET, os.path.join(HERE, "benchmark", "vaers_v2_2023.json"), lab)


def build_2024(folder_2024):
    build(folder_2024, seed=2028, path=TESTSET_2024)
    d = json.load(open(TESTSET_2024)); d["v2_protocol_sha256"] = sha(V2_PROTOCOL)
    json.dump(d, open(TESTSET_2024, "w"), indent=1)


def run_2024(folder_2024, folder_2023):
    from open_engine import OpenEngine
    tmp = {}
    for name, (eng, lab) in (("v1", (OpenEngine.v1(), "OpenEngine() as shipped: close_p 0.01")), ("v2", v2_engine(folder_2023))):
        path = os.path.join(HERE, "benchmark", f"vaers_2024_{name}.json")
        run(folder_2024, eng, TESTSET_2024, path, lab)
        tmp[name] = json.load(open(path))
    json.dump({"v2_protocol_sha256": sha(V2_PROTOCOL), **tmp}, open(os.path.join(HERE, "benchmark", "vaers_2024.json"), "w"), indent=1)


V3_PROTOCOL = os.path.join(HERE, "benchmark", "v3_protocol.md")
TESTSET_2025 = os.path.join(HERE, "benchmark", "vaers_testset_2025.json")


def build_2025(folder_2025):
    build(folder_2025, seed=2029, path=TESTSET_2025)
    d = json.load(open(TESTSET_2025)); d["v3_protocol_sha256"] = sha(V3_PROTOCOL)
    json.dump(d, open(TESTSET_2025, "w"), indent=1)


def run_v3(folder, testset, tag, with_v2=True):
    """v2 as shipped and v3 (vaccine names, source="spontaneous") on one test set."""
    from open_engine import OpenEngine
    out = {"v3_protocol_sha256": sha(V3_PROTOCOL)}
    if tag == "2024":  # the pre-amendment v3, kept for the record
        runs = [("v3", OpenEngine(vaccine_aliases=True), "v3: doc_open_v2, spontaneous close_p 0.1, vaccine names", "spontaneous", False)]
    else:
        runs = [("v31", OpenEngine(vaccine_aliases=True), "v3.1: doc_open_v2, close_p 0.001, vaccine names, product field", None, True)]
    if with_v2:
        runs.insert(0, ("v2", OpenEngine(vaccine_aliases=False), "v2: OpenEngine() as shipped, close_p 0.001", None, False))
    for name, eng, lab, source, prods in runs:
        path = os.path.join(HERE, "benchmark", f"vaers_{tag}_{name}.json")
        run(folder, eng, testset, path, lab, source=source, use_products=prods)
        out[name] = json.load(open(path))
    json.dump(out, open(os.path.join(HERE, "benchmark", f"vaers_{tag}_v3test.json"), "w"), indent=1)


def run_2025(folder_2025):
    run_v3(folder_2025, TESTSET_2025, "2025")


def run_2024_v3(folder_2024):
    run_v3(folder_2024, TESTSET_2024, "2024", with_v2=False)


if __name__ == "__main__":
    cmd = {"build": build, "run": run, "run-v2": run_v2, "build-2024": build_2024, "run-2024": run_2024,
           "build-2025": build_2025, "run-2025": run_2025, "run-2024-v3": run_2024_v3}[sys.argv[1]]
    cmd(*sys.argv[2:])
