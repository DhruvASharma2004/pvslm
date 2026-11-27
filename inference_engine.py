#!/usr/bin/env python3
"""
PV-SLM concept prototype
Module 3: Rule-based baseline engine

This is NOT a language model. It is a transparent, rule-based baseline that shows the
workflow the planned model would automate:
  narrative -> MedDRA PT -> ICH E2A seriousness -> label expectedness ->
  Naranjo (all 10 questions) + WHO-UMC -> evidence sentence -> human-review routing

The keyword lists and label table were written from the 6 DEV cases only. They are
expected to fail on events and confounders outside that list; evaluate_pv_slm.py
measures this on 3 HELD-OUT cases. A fine-tuned model would replace these rules.

Every output record carries a SHA-256 hash of its content so a reviewer can detect
later edits. This is a building block for an audit trail; it is not, by itself,
21 CFR Part 11 compliance.
"""

import hashlib
import json
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from data_pipeline import NARANJO_QUESTIONS, naranjo_category

# Demo MedDRA subset (DEV events only). Codes must be confirmed in licensed MedDRA.
MEDDRA_SUBSET: List[Dict[str, Any]] = [
    {"pt_code": "10022611", "pt_term": "Interstitial lung disease",
     "keywords": ["interstitial lung disease", "pneumonitis", "ground-glass"]},
    {"pt_code": "10008111", "pt_term": "Cerebral haemorrhage",
     "keywords": ["intracerebral hemorrhage", "intracerebral haemorrhage", "cerebral haemorrhage"]},
    {"pt_code": "10083338", "pt_term": "Immune effector cell-associated neurotoxicity syndrome",
     "keywords": ["icans", "immune effector cell-associated neurotoxicity"]},
    {"pt_code": "10039020", "pt_term": "Rhabdomyolysis",
     "keywords": ["rhabdomyolysis"]},
    {"pt_code": "10010744", "pt_term": "Conjunctivitis allergic",
     "keywords": ["allergic conjunctivitis"]},
    {"pt_code": "10028813", "pt_term": "Nausea",
     "keywords": ["nausea"]},
]

# Events treated as medically important (subset, DEV events only)
MEDICALLY_IMPORTANT_PTS = {"Interstitial lung disease", "Cerebral haemorrhage",
                           "Rhabdomyolysis",
                           "Immune effector cell-associated neurotoxicity syndrome"}

# Demo label table (DEV drug-event pairs only)
LABEL_TABLE: Dict[tuple, str] = {
    ("trastuzumab deruxtecan", "Interstitial lung disease"): "Listed (Boxed Warning, US label)",
    ("semaglutide", "Nausea"): "Listed (Adverse Reactions, US label)",
    ("dupilumab", "Conjunctivitis allergic"): "Listed (Warnings and Precautions, US label)",
    ("atorvastatin", "Rhabdomyolysis"): "Listed (Warnings and Precautions, US label)",
    ("axicabtagene ciloleucel", "Immune effector cell-associated neurotoxicity syndrome"):
        "Listed (Boxed Warning, US label)",
    ("pvx-101", "Cerebral haemorrhage"): "Unexpected (not listed in Investigator's Brochure)",
}

# Confounder cues (DEV cases only)
CONFOUNDER_CUES = ["marathon", "aspirin"]
# DEV cues only. Two phrases copied from HELD-OUT narratives were removed on 2026-11-27
# because they inflated the held-out result (see README).
ALTERNATIVE_RULED_OUT_CUES = ["infectious workup was negative"]
OBJECTIVE_EVIDENCE_CUES = ["ct demonstrated", "ct confirmed", "slit-lamp", "creatine kinase",
                           "ice score", "colonoscopy", "biopsy", "serum creatinine"]
WITHDRAWAL_CUES = ["discontinued", "stopped", "held", "withheld"]
IMPROVEMENT_CUES = ["resolution", "resolved", "improved", "improvement", "trended down", "recovery"]
SINGLE_DOSE_CUES = ["single infusion", "single dose"]


def _any(text: str, cues: List[str]) -> bool:
    return any(c in text for c in cues)


class RuleBasedBaseline:
    model_version = "rule-baseline-0.2 (no ML model)"

    def code_meddra(self, text: str) -> Optional[Dict[str, Any]]:
        best, best_hits = None, 0
        for entry in MEDDRA_SUBSET:
            hits = sum(1 for k in entry["keywords"] if k in text)
            if hits > best_hits:
                best, best_hits = entry, hits
        if best is None:
            return None
        return {"pt_code": best["pt_code"], "pt_term": best["pt_term"], "keyword_hits": best_hits}

    def seriousness(self, text: str, pt_term: Optional[str]) -> List[str]:
        crit = []
        if re.search(r"\b(died|death|fatal)\b", text):
            crit.append("Death")
        if re.search(r"life-threatening|requiring norepinephrine|vasopressor|intubat", text):
            crit.append("Life-threatening")
        if re.search(r"extended (his|her|the) hospital stay|prolonged hospitali", text):
            crit.append("Prolonged hospitalisation")
        elif "no hospitalization" not in text and re.search(r"\b(admitted|admission)\b", text):
            crit.append("Hospitalisation")
        if re.search(r"persistent disability|permanent disability", text):
            crit.append("Disability")
        if pt_term in MEDICALLY_IMPORTANT_PTS:
            crit.append("Medically important")
        return crit

    def naranjo(self, text: str, expectedness: str) -> Dict[str, int]:
        withdrawn = _any(text, WITHDRAWAL_CUES)
        improved = _any(text, IMPROVEMENT_CUES)
        ans = {q: 0 for q in NARANJO_QUESTIONS}
        ans["q1_previous_conclusive_reports"] = 1 if expectedness.startswith("Listed") else 0
        ans["q2_event_after_drug"] = 2 if re.search(r"\b(after|post-infusion|into)\b", text) else 0
        ans["q3_improved_on_discontinuation_or_antagonist"] = 1 if (withdrawn and improved) else 0
        if "positive rechallenge" in text or "recurred" in text:
            ans["q4_reappeared_on_readministration"] = 2
        if _any(text, CONFOUNDER_CUES):
            ans["q5_alternative_causes"] = -1
        elif _any(text, ALTERNATIVE_RULED_OUT_CUES):
            ans["q5_alternative_causes"] = 2
        if re.search(r"trough of \d+.*above the target", text):
            ans["q7_toxic_drug_level"] = 1
        ans["q10_objective_evidence"] = 1 if _any(text, OBJECTIVE_EVIDENCE_CUES) else 0
        return ans

    def who_umc(self, text: str) -> str:
        if _any(text, CONFOUNDER_CUES):
            return "Possible"
        withdrawn, improved = _any(text, WITHDRAWAL_CUES), _any(text, IMPROVEMENT_CUES)
        if ("positive rechallenge" in text or "recurred" in text) and withdrawn and improved:
            return "Certain"
        if (withdrawn and improved) or (_any(text, SINGLE_DOSE_CUES) and improved):
            return "Probable"
        return "Possible"

    def evidence_sentence(self, narrative: str, meddra: Optional[Dict[str, Any]]) -> str:
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", narrative) if s.strip()]
        if meddra:
            kws = next(e["keywords"] for e in MEDDRA_SUBSET if e["pt_code"] == meddra["pt_code"])
            for s in sentences:
                if any(k in s.lower() for k in kws):
                    return s
        return sentences[0]

    def predict(self, case: Dict[str, Any]) -> Dict[str, Any]:
        narrative = case["raw_narrative"]
        text = narrative.lower()
        drug = case["suspect_drug"]

        meddra = self.code_meddra(text)
        pt_term = meddra["pt_term"] if meddra else None
        criteria = self.seriousness(text, pt_term)
        is_serious = bool(criteria)
        expectedness = LABEL_TABLE.get((drug.lower(), pt_term), "Unknown - not in demo label table")
        answers = self.naranjo(text, expectedness)
        score = sum(answers.values())
        who = self.who_umc(text)

        reasons = []
        if meddra is None:
            reasons.append("event not in MedDRA subset - needs human coding")
        if is_serious and not expectedness.startswith("Listed"):
            reasons.append("serious and not confirmed as listed - check for expedited reporting")
        if _any(text, CONFOUNDER_CUES):
            reasons.append("confounder detected")

        record = {
            "case_id": case["case_id"],
            "suspect_drug": drug,
            "meddra_pt": meddra,
            "seriousness": {"is_serious": is_serious, "criteria": criteria},
            "label_expectedness": expectedness,
            "naranjo": {"answers": answers, "score": score, "category": naranjo_category(score)},
            "who_umc": who,
            "evidence_sentence": self.evidence_sentence(narrative, meddra),
            "human_review": {"priority": bool(reasons), "reasons": reasons,
                             "note": "All outputs are suggestions; a qualified reviewer makes the final call."},
        }
        record["integrity"] = {
            "engine": self.model_version,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "sha256": hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest(),
        }
        return record


if __name__ == "__main__":
    from data_pipeline import SYNTHETIC_CASES
    print(json.dumps(RuleBasedBaseline().predict(SYNTHETIC_CASES[0]), indent=2))
