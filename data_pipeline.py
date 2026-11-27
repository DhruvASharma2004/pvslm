#!/usr/bin/env python3
"""
PV-SLM concept prototype
Module 1: Synthetic case set + SFT/DPO dataset builder

IMPORTANT
- Every case below is SYNTHETIC. The narratives were written for this demo; they are
  not real patients and not taken from FAERS, EHRs or any sponsor database.
- Marketed drug names are used so the label-expectedness logic can be demonstrated.
  "PVX-101" is a FICTIONAL investigational compound.
- MedDRA codes are for demonstration only and must be confirmed in a licensed MedDRA
  browser before any real use.
- Output is E2B(R3)-inspired JSON. It is NOT a validated ICH E2B(R3) XML message.

Cases are split into:
- DEV cases (6): used to write the rule-based baseline in inference_engine.py
- HELD-OUT cases (3): never used to write the rules; they show how the baseline fails
  on events and confounders it has not seen.
"""

import hashlib
import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, List

# Naranjo question keys (Naranjo et al., Clin Pharmacol Ther 1981)
NARANJO_QUESTIONS = [
    "q1_previous_conclusive_reports",
    "q2_event_after_drug",
    "q3_improved_on_discontinuation_or_antagonist",
    "q4_reappeared_on_readministration",
    "q5_alternative_causes",
    "q6_reaction_on_placebo",
    "q7_toxic_drug_level",
    "q8_dose_response",
    "q9_similar_reaction_before",
    "q10_objective_evidence",
]


def naranjo_category(score: int) -> str:
    if score >= 9:
        return "Definite"
    if score >= 5:
        return "Probable"
    if score >= 1:
        return "Possible"
    return "Doubtful"


SYNTHETIC_CASES: List[Dict[str, Any]] = [
    # ------------------------------------------------------------------ DEV
    {
        "case_id": "SYN-001",
        "split": "dev",
        "source_type": "Hospital discharge summary (synthetic)",
        "raw_narrative": (
            "A 64-year-old female with metastatic HER2+ breast cancer was receiving trastuzumab "
            "deruxtecan 5.4 mg/kg IV every 3 weeks. Concomitant medications included lisinopril and "
            "metformin. Twenty-one days after cycle 3, she presented with progressive dyspnea, dry cough "
            "and hypoxia (SpO2 86% on room air) and was admitted. High-resolution chest CT demonstrated "
            "bilateral ground-glass opacities consistent with grade 3 interstitial lung disease "
            "(pneumonitis). Infectious workup was negative. Trastuzumab deruxtecan was permanently "
            "discontinued and IV methylprednisolone was started, with clinical resolution over 14 days. "
            "Rechallenge was not attempted."
        ),
        "suspect_drug": "Trastuzumab deruxtecan",
        "concomitant_drugs": ["lisinopril", "metformin"],
        "gold": {
            "meddra_pt_code": "10022611",
            "meddra_pt_term": "Interstitial lung disease",
            "is_serious": True,
            "seriousness_criteria": ["Hospitalisation", "Medically important"],
            "label_expectedness": "Listed (Boxed Warning, US label)",
            "naranjo_answers": {"q1_previous_conclusive_reports": 1, "q2_event_after_drug": 2,
                                "q3_improved_on_discontinuation_or_antagonist": 1,
                                "q5_alternative_causes": 2, "q10_objective_evidence": 1},
            "who_umc": "Probable",
        },
    },
    {
        "case_id": "SYN-002",
        "split": "dev",
        "source_type": "Patient support call transcript (synthetic)",
        "raw_narrative": (
            "Caller is a 52-year-old male taking semaglutide 1 mg SC weekly for type 2 diabetes. He reports "
            "mild intermittent nausea and two episodes of non-bloody vomiting 48 hours after his second dose "
            "at the 1 mg step. No abdominal tenderness and normal serum lipase on an outpatient lab check. "
            "He continued weekly injections and symptoms resolved by week 4 without dose change. "
            "No hospitalization required."
        ),
        "suspect_drug": "Semaglutide",
        "concomitant_drugs": [],
        "gold": {
            "meddra_pt_code": "10028813",
            "meddra_pt_term": "Nausea",
            "is_serious": False,
            "seriousness_criteria": [],
            "label_expectedness": "Listed (Adverse Reactions, US label)",
            "naranjo_answers": {"q1_previous_conclusive_reports": 1, "q2_event_after_drug": 2},
            "who_umc": "Possible",
        },
    },
    {
        "case_id": "SYN-003",
        "split": "dev",
        "source_type": "Investigator SAE report, Phase 3 trial (synthetic)",
        "raw_narrative": (
            "A 71-year-old male in a Phase 3 atrial fibrillation trial was receiving the investigational "
            "oral Factor XIa inhibitor PVX-101 (fictional compound) 100 mg twice daily together with "
            "aspirin 81 mg daily. Fourteen days after randomization he developed sudden severe headache, "
            "left-sided weakness and slurred speech. Non-contrast head CT confirmed an acute right basal "
            "ganglia intracerebral hemorrhage measuring 2.8 cm. Study drug was withheld and he was admitted "
            "to the neurosurgical ICU; outcome is not yet known."
        ),
        "suspect_drug": "PVX-101",
        "concomitant_drugs": ["aspirin 81 mg"],
        "gold": {
            "meddra_pt_code": "10008111",
            "meddra_pt_term": "Cerebral haemorrhage",
            "is_serious": True,
            "seriousness_criteria": ["Hospitalisation", "Medically important"],
            "label_expectedness": "Unexpected (not listed in Investigator's Brochure)",
            "naranjo_answers": {"q2_event_after_drug": 2, "q5_alternative_causes": -1,
                                "q10_objective_evidence": 1},
            "who_umc": "Possible",
        },
    },
    {
        "case_id": "SYN-004",
        "split": "dev",
        "source_type": "Literature case report (synthetic)",
        "raw_narrative": (
            "A 45-year-old female receiving dupilumab 300 mg every 2 weeks for severe atopic dermatitis "
            "developed bilateral conjunctival injection, tearing and ocular itching 6 weeks after starting "
            "treatment. Slit-lamp examination confirmed non-infectious allergic conjunctivitis. Dupilumab "
            "was held for 4 weeks with complete resolution; after re-initiation at the same dose, "
            "conjunctivitis recurred within 10 days (positive rechallenge)."
        ),
        "suspect_drug": "Dupilumab",
        "concomitant_drugs": ["topical tacrolimus"],
        "gold": {
            "meddra_pt_code": "10010744",
            "meddra_pt_term": "Conjunctivitis allergic",
            "is_serious": False,
            "seriousness_criteria": [],
            "label_expectedness": "Listed (Warnings and Precautions, US label)",
            # Q5 = 0: atopic disease itself can cause allergic conjunctivitis
            "naranjo_answers": {"q1_previous_conclusive_reports": 1, "q2_event_after_drug": 2,
                                "q3_improved_on_discontinuation_or_antagonist": 1,
                                "q4_reappeared_on_readministration": 2, "q10_objective_evidence": 1},
            "who_umc": "Certain",
        },
    },
    {
        "case_id": "SYN-005",
        "split": "dev",
        "source_type": "Patient portal submission (synthetic)",
        "raw_narrative": (
            "A 58-year-old male started atorvastatin 40 mg daily for hyperlipidemia 10 days ago. He reports "
            "severe thigh muscle pain, dark tea-colored urine and weakness after completing a marathon over "
            "the weekend. Urgent care labs showed creatine kinase of 18,400 U/L and creatinine of 1.9 mg/dL, "
            "consistent with acute rhabdomyolysis. He was admitted for IV hydration and atorvastatin was "
            "stopped; creatine kinase trended down over 5 days."
        ),
        "suspect_drug": "Atorvastatin",
        "concomitant_drugs": [],
        "gold": {
            "meddra_pt_code": "10039020",
            "meddra_pt_term": "Rhabdomyolysis",
            "is_serious": True,
            "seriousness_criteria": ["Hospitalisation", "Medically important"],
            "label_expectedness": "Listed (Warnings and Precautions, US label)",
            "naranjo_answers": {"q1_previous_conclusive_reports": 1, "q2_event_after_drug": 2,
                                "q3_improved_on_discontinuation_or_antagonist": 1,
                                "q5_alternative_causes": -1, "q10_objective_evidence": 1},
            "who_umc": "Possible",
        },
    },
    {
        "case_id": "SYN-006",
        "split": "dev",
        "source_type": "Cell therapy registry report (synthetic)",
        "raw_narrative": (
            "A 39-year-old female with relapsed/refractory diffuse large B-cell lymphoma received a single "
            "infusion of axicabtagene ciloleucel after fludarabine/cyclophosphamide lymphodepletion. Six days "
            "post-infusion she developed fever of 39.8 C, hypotension requiring norepinephrine, confusion, "
            "expressive aphasia and tremor (ICE score 2/10). She was admitted to the ICU with grade 3 ICANS "
            "(immune effector cell-associated neurotoxicity syndrome) and concurrent grade 2 CRS, and was "
            "treated with dexamethasone and tocilizumab, with neurological recovery by day 12."
        ),
        "suspect_drug": "Axicabtagene ciloleucel",
        "concomitant_drugs": ["fludarabine", "cyclophosphamide"],
        "gold": {
            # PT code not independently confirmed - verify in a licensed MedDRA browser
            "meddra_pt_code": "10083338",
            "meddra_pt_term": "Immune effector cell-associated neurotoxicity syndrome",
            "is_serious": True,
            "seriousness_criteria": ["Life-threatening", "Hospitalisation", "Medically important"],
            "label_expectedness": "Listed (Boxed Warning, US label)",
            # Single infusion: no dechallenge possible, steroids are not a specific antagonist,
            # so Naranjo under-scores this case - a known limitation of Naranjo for cell therapies.
            "naranjo_answers": {"q1_previous_conclusive_reports": 1, "q2_event_after_drug": 2,
                                "q10_objective_evidence": 1},
            "who_umc": "Probable",
        },
    },
    # ------------------------------------------------------------- HELD-OUT
    {
        "case_id": "SYN-101",
        "split": "held_out",
        "source_type": "Emergency department note (synthetic)",
        "raw_narrative": (
            "A 61-year-old female on lisinopril 20 mg daily for 3 years presented with rapidly "
            "progressive swelling of the lips and tongue without urticaria. She had no new foods, no insect "
            "stings and no history of allergy. She was admitted for airway observation, lisinopril was "
            "stopped and the swelling resolved within 48 hours."
        ),
        "suspect_drug": "Lisinopril",
        "concomitant_drugs": [],
        "gold": {
            "meddra_pt_code": "10002424",
            "meddra_pt_term": "Angioedema",
            "is_serious": True,
            "seriousness_criteria": ["Hospitalisation", "Medically important"],
            "label_expectedness": "Listed (Warnings and Precautions, US label)",
            "naranjo_answers": {"q1_previous_conclusive_reports": 1, "q2_event_after_drug": 2,
                                "q3_improved_on_discontinuation_or_antagonist": 1,
                                "q5_alternative_causes": 2},
            "who_umc": "Probable",
        },
    },
    {
        "case_id": "SYN-102",
        "split": "held_out",
        "source_type": "Oncology clinic note (synthetic)",
        "raw_narrative": (
            "A 66-year-old male with metastatic melanoma developed watery diarrhea up to 8 times daily and "
            "abdominal cramping 9 weeks after starting pembrolizumab. Stool testing for C. difficile and "
            "enteric pathogens was negative. Colonoscopy showed diffuse colitis consistent with "
            "immune-mediated colitis. He was admitted, pembrolizumab was held and IV methylprednisolone "
            "was given, with improvement over 6 days."
        ),
        "suspect_drug": "Pembrolizumab",
        "concomitant_drugs": [],
        "gold": {
            "meddra_pt_code": "10009887",
            "meddra_pt_term": "Colitis",
            "is_serious": True,
            "seriousness_criteria": ["Hospitalisation"],
            "label_expectedness": "Listed (Warnings and Precautions, US label)",
            "naranjo_answers": {"q1_previous_conclusive_reports": 1, "q2_event_after_drug": 2,
                                "q3_improved_on_discontinuation_or_antagonist": 1,
                                "q5_alternative_causes": 2, "q10_objective_evidence": 1},
            "who_umc": "Probable",
        },
    },
    {
        "case_id": "SYN-103",
        "split": "held_out",
        "source_type": "Inpatient pharmacy report (synthetic)",
        "raw_narrative": (
            "A 74-year-old male hospitalized with cellulitis received IV vancomycin together with "
            "piperacillin-tazobactam and had a contrast-enhanced CT on day 2. On day 5 his serum creatinine "
            "rose from 0.9 to 2.6 mg/dL with a vancomycin trough of 28 mg/L, above the target range. "
            "Vancomycin was stopped and creatinine improved to 1.3 mg/dL over one week. The event extended "
            "his hospital stay by 4 days."
        ),
        "suspect_drug": "Vancomycin",
        "concomitant_drugs": ["piperacillin-tazobactam", "iodinated contrast"],
        "gold": {
            "meddra_pt_code": "10069339",
            "meddra_pt_term": "Acute kidney injury",
            "is_serious": True,
            "seriousness_criteria": ["Prolonged hospitalisation", "Medically important"],
            "label_expectedness": "Listed (Warnings and Precautions, US label)",
            "naranjo_answers": {"q1_previous_conclusive_reports": 1, "q2_event_after_drug": 2,
                                "q3_improved_on_discontinuation_or_antagonist": 1,
                                "q5_alternative_causes": -1, "q7_toxic_drug_level": 1,
                                "q10_objective_evidence": 1},
            "who_umc": "Possible",
        },
    },
]


def gold_naranjo_score(case: Dict[str, Any]) -> int:
    return sum(case["gold"]["naranjo_answers"].values())


SYSTEM_PROMPT = (
    "You are a pharmacovigilance case-processing assistant. From the adverse event narrative, extract "
    "structured case fields, propose a MedDRA Preferred Term, classify ICH E2A seriousness, answer the "
    "Naranjo questions, give a WHO-UMC causality category, and quote the exact sentence that supports the "
    "event. If you are unsure, say so and recommend human review."
)


def _target_payload(case: Dict[str, Any]) -> Dict[str, Any]:
    g = case["gold"]
    score = gold_naranjo_score(case)
    return {
        "case_id": case["case_id"],
        "suspect_drug": case["suspect_drug"],
        "concomitant_drugs": case["concomitant_drugs"],
        "meddra_pt": {"code": g["meddra_pt_code"], "term": g["meddra_pt_term"]},
        "seriousness": {"is_serious": g["is_serious"], "criteria": g["seriousness_criteria"]},
        "label_expectedness": g["label_expectedness"],
        "naranjo": {"answers": g["naranjo_answers"], "score": score,
                    "category": naranjo_category(score)},
        "who_umc": g["who_umc"],
    }


def build_sft_example(case: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": f"sft_{case['case_id']}",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Source: {case['source_type']}\nNarrative:\n{case['raw_narrative']}"},
            {"role": "assistant", "content": json.dumps(_target_payload(case), indent=2)},
        ],
    }


def build_dpo_example(case: Dict[str, Any]) -> Dict[str, Any]:
    """Chosen = reference answer. Rejected = typical failure modes (under-called seriousness,
    over-called causality, and an evidence quote that does not appear in the narrative)."""
    chosen = _target_payload(case)
    rejected = json.loads(json.dumps(chosen))
    rejected["seriousness"] = {"is_serious": False, "criteria": []}
    rejected["who_umc"] = "Certain"
    rejected["evidence_quote"] = "The reaction was confirmed as drug-induced."  # not in narrative
    return {
        "id": f"dpo_{case['case_id']}",
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Source: {case['source_type']}\nNarrative:\n{case['raw_narrative']}"},
        ],
        "chosen": [{"role": "assistant", "content": json.dumps(chosen, indent=2)}],
        "rejected": [{"role": "assistant", "content": json.dumps(rejected, indent=2)}],
    }


def _sha256(path: str) -> str:
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def generate_datasets(output_dir: str) -> Dict[str, Any]:
    """Writes SFT/DPO JSONL from DEV cases only (held-out cases are never used for training)."""
    os.makedirs(output_dir, exist_ok=True)
    dev = [c for c in SYNTHETIC_CASES if c["split"] == "dev"]

    sft_path = os.path.join(output_dir, "pv_slm_sft_train.jsonl")
    dpo_path = os.path.join(output_dir, "pv_slm_dpo_preferences.jsonl")
    cases_path = os.path.join(output_dir, "synthetic_cases.json")

    with open(sft_path, "w", encoding="utf-8") as fh:
        for c in dev:
            fh.write(json.dumps(build_sft_example(c)) + "\n")
    with open(dpo_path, "w", encoding="utf-8") as fh:
        for c in dev:
            fh.write(json.dumps(build_dpo_example(c)) + "\n")
    with open(cases_path, "w", encoding="utf-8") as fh:
        json.dump(SYNTHETIC_CASES, fh, indent=2)

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "note": "All cases are synthetic. 6 dev examples is a format demonstration, not a training set.",
        "dev_cases": len(dev),
        "held_out_cases": len(SYNTHETIC_CASES) - len(dev),
        "files": {
            "sft": {"path": os.path.basename(sft_path), "sha256": _sha256(sft_path)},
            "dpo": {"path": os.path.basename(dpo_path), "sha256": _sha256(dpo_path)},
            "cases": {"path": os.path.basename(cases_path), "sha256": _sha256(cases_path)},
        },
    }


if __name__ == "__main__":
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifacts", "data")
    print(json.dumps(generate_datasets(out), indent=2))
