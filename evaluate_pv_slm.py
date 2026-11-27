#!/usr/bin/env python3
"""
PV-SLM concept prototype
Module 4: Evaluation

Part A - Case processing: runs the rule-based baseline on the 6 DEV and 3 HELD-OUT
synthetic cases and compares it with the reference labels. DEV results only show the
logic runs end to end (the rules were written on those cases). HELD-OUT results show
how the baseline behaves on unseen events.

Part B - Disproportionality: PRR / ROR / BCPNN IC on REAL report counts retrieved
from the public FDA Adverse Event Reporting System via the openFDA API.
Caveats: openFDA counts are reports, not patients; duplicates are not removed; the
drug filter includes every reported role (suspect and concomitant); spontaneous
reporting is affected by notoriety and stimulated reporting. These are known,
already-labelled associations used as positive controls, not new signals.
"""

import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, List

from data_pipeline import SYNTHETIC_CASES, generate_datasets, gold_naranjo_score, naranjo_category
from inference_engine import RuleBasedBaseline
from model_architecture import disproportionality

OPENFDA_SNAPSHOT = {
    "source": "openFDA drug/event endpoint (FAERS)",
    "openfda_last_updated": "2026-10-28",
    "retrieved_on": "2026-11-10",
    "query_notes": ("drug = patient.drug.openfda.generic_name, event = "
                    "patient.reaction.reactionmeddrapt.exact; counts are meta.results.total"),
    "total_reports": 21054159,
    "pairs": [
        {"drug": "Fam-trastuzumab deruxtecan", "event": "Interstitial lung disease",
         "n_drug_event": 1100, "n_drug": 10910, "n_event": 48472},
        {"drug": "Axicabtagene ciloleucel", "event": "Immune effector cell-associated neurotoxicity syndrome",
         "n_drug_event": 2149, "n_drug": 10160, "n_event": 5929},
        {"drug": "Atorvastatin calcium", "event": "Rhabdomyolysis",
         "n_drug_event": 2253, "n_drug": 248743, "n_event": 41745},
        {"drug": "Dupilumab", "event": "Conjunctivitis",
         "n_drug_event": 6096, "n_drug": 518489, "n_event": 18570},
        {"drug": "Semaglutide", "event": "Nausea",
         "n_drug_event": 11150, "n_drug": 78023, "n_event": 792262},
    ],
}


def evaluate_cases() -> Dict[str, Any]:
    engine = RuleBasedBaseline()
    rows, predictions = [], []
    for case in SYNTHETIC_CASES:
        pred = engine.predict(case)
        predictions.append(pred)
        g = case["gold"]
        gold_score = gold_naranjo_score(case)
        pt = pred["meddra_pt"]
        rows.append({
            "case_id": case["case_id"],
            "split": case["split"],
            "meddra": ("correct" if pt and pt["pt_code"] == g["meddra_pt_code"]
                       else "not coded (routed to human)" if pt is None else "wrong"),
            "seriousness_correct": pred["seriousness"]["is_serious"] == g["is_serious"],
            "naranjo_pred": pred["naranjo"]["score"],
            "naranjo_gold": gold_score,
            "naranjo_category_correct": pred["naranjo"]["category"] == naranjo_category(gold_score),
            "who_umc_pred": pred["who_umc"],
            "who_umc_gold": g["who_umc"],
            "who_umc_correct": pred["who_umc"] == g["who_umc"],
            "evidence_sentence_in_narrative": pred["evidence_sentence"] in case["raw_narrative"],
            "priority_human_review": pred["human_review"]["priority"],
        })

    def summary(split: str) -> Dict[str, Any]:
        r = [x for x in rows if x["split"] == split]
        n = len(r)
        return {
            "n_cases": n,
            "meddra_correct": f"{sum(x['meddra'] == 'correct' for x in r)}/{n}",
            "meddra_not_coded_routed": f"{sum(x['meddra'].startswith('not coded') for x in r)}/{n}",
            "meddra_wrong": f"{sum(x['meddra'] == 'wrong' for x in r)}/{n}",
            "seriousness_correct": f"{sum(x['seriousness_correct'] for x in r)}/{n}",
            "naranjo_category_correct": f"{sum(x['naranjo_category_correct'] for x in r)}/{n}",
            "who_umc_correct": f"{sum(x['who_umc_correct'] for x in r)}/{n}",
            "evidence_sentence_verbatim": f"{sum(x['evidence_sentence_in_narrative'] for x in r)}/{n}",
        }

    return {"summary": {"dev": summary("dev"), "held_out": summary("held_out")},
            "per_case": rows, "predictions": predictions}


def evaluate_signals(live: bool = False) -> List[Dict[str, Any]]:
    """Snapshot counts by default; with live=True, fetch today's counts from openFDA and fall
    back to the snapshot for any pair that cannot be fetched."""
    out = []
    for p in OPENFDA_SNAPSHOT["pairs"]:
        counts, source = dict(p, n_total=OPENFDA_SNAPSHOT["total_reports"]), "snapshot 2026-11-10"
        if live:
            try:
                from openfda_live import live_counts
                counts = live_counts(p["drug"], p["event"])
                source = f"live openFDA (data updated {counts['openfda_last_updated']})"
            except Exception as e:  # network or API failure: keep the snapshot
                source = f"snapshot 2026-11-10 (live fetch failed: {type(e).__name__})"
        stats = disproportionality(counts["n_drug_event"], counts["n_drug"], counts["n_event"],
                                   counts["n_total"])
        out.append({"drug": p["drug"], "event": p["event"], "count_source": source, **stats})
    return out


def evaluate_all(live: bool = False) -> Dict[str, Any]:
    base = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base, "artifacts", "data")
    out_dir = os.path.join(base, "artifacts", "evaluation")
    os.makedirs(out_dir, exist_ok=True)

    manifest = generate_datasets(data_dir)
    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "what_this_is": ("Rule-based baseline on synthetic cases + disproportionality on real FAERS "
                         "counts. No machine-learning model has been trained or evaluated."),
        "dataset_manifest": manifest,
        "case_processing": evaluate_cases(),
        "faers_disproportionality": {"snapshot": {k: v for k, v in OPENFDA_SNAPSHOT.items() if k != "pairs"},
                                     "results": evaluate_signals(live)},
    }
    path = os.path.join(out_dir, "pv_slm_benchmark_evaluation_report.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    return report


if __name__ == "__main__":
    import sys
    rep = evaluate_all(live="--live" in sys.argv)
    print("=== Case processing (rule-based baseline, synthetic cases) ===")
    print(json.dumps(rep["case_processing"]["summary"], indent=2))
    for r in rep["case_processing"]["per_case"]:
        print(f"{r['case_id']:8} {r['split']:8} MedDRA={r['meddra']:28} serious_ok={r['seriousness_correct']!s:5} "
              f"Naranjo {r['naranjo_pred']}/{r['naranjo_gold']} WHO {r['who_umc_pred']}/{r['who_umc_gold']} "
              f"review={r['priority_human_review']}")
    print("\n=== FAERS disproportionality (openFDA, real counts) ===")
    for s in rep["faers_disproportionality"]["results"]:
        print(f"{s['drug']:28} {s['event'][:40]:40} n={s['observed']:6} E={s['expected']:8} "
              f"PRR={s['prr']:6} ROR={s['ror']:6} IC025={s['ic_025']:5} flag={s['disproportionate']}  [{s['count_source']}]")
