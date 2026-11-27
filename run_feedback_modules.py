#!/usr/bin/env python3
"""
PV-SLM concept prototype
Runs the three modules added after reviewer feedback (November 2026):
  - small_n_signals.py      signal detection with one or two cases
  - causality_assessment.py transparent causality with uncertainty and follow-up questions
  - qc_checks.py            automated quality control
Writes artifacts/feedback/feedback_modules_report.json. Standard library only.
"""

import json
import os
from datetime import datetime, timezone

import causality_assessment
import qc_checks
import small_n_signals
from data_pipeline import SYNTHETIC_CASES
from inference_engine import RuleBasedBaseline
from novel_drug_cases import REFERENCE_SAFETY_INFO, STRUCTURED_CASES

QC_AS_OF = "2026-11-27"  # fixed so results are reproducible


def main():
    signals = small_n_signals.run(STRUCTURED_CASES)
    causality = causality_assessment.run(SYNTHETIC_CASES, STRUCTURED_CASES, REFERENCE_SAFETY_INFO)
    baseline_records = [RuleBasedBaseline().predict(c) for c in SYNTHETIC_CASES]
    qc = qc_checks.run(STRUCTURED_CASES, REFERENCE_SAFETY_INFO, baseline_records, QC_AS_OF)

    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "what_this_is": ("Rule-based and statistical modules on SYNTHETIC cases and FICTIONAL drugs. "
                         "Background rates are illustrative placeholders. No model trained; not validated."),
        "small_n_signal_detection": signals,
        "causality_assessment": causality,
        "quality_control": qc,
    }
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifacts", "feedback")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "feedback_modules_report.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, default=str)

    print("=== 1. Signal detection with one or two cases ===")
    for s in signals:
        std = s.get("standard_disproportionality", {})
        print(f"{s['scenario']}\n   standard method flags: {std.get('disproportionate', 'n/a (no database counts)')}"
              f" | triage: {s['triage']['decision']}")
        for r in s["triage"]["reasons"]:
            print(f"     - {r}")
    print("\n=== 2. Causality assessment ===")
    print(json.dumps(causality["summary"], indent=2))
    for r in causality["cases"]:
        n = r["naranjo"]
        print(f"{r['case_id']:8} Naranjo {n['score']:>3} {n['category']:9} key-item range "
              f"{n['range_if_key_items_answered']}  WHO-UMC {r['who_umc']['category']:25} flags: {len(r['flags'])}")
    print(f"\n=== 3. Quality control (as of {QC_AS_OF}) ===")
    for f in qc["findings"]:
        print(f"[{f['severity']:8}] {f['case_id']} {f['check']:15} {f['detail']}")
    print(f"False alarms on clean cases: {len(qc['false_alarms_on_clean_cases'])}")
    td = qc["integrity"]["tamper_demo"]
    print(f"Integrity: {sum(r['hash_matches'] for r in qc['integrity']['original_records'])}/"
          f"{len(qc['integrity']['original_records'])} original records verify; edited record detected: "
          f"{not td['hash_matches']}")
    print(f"\nFull report: {path}")


if __name__ == "__main__":
    main()
