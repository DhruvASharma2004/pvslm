#!/usr/bin/env python3
"""
PV-SLM concept prototype
Module 7: Transparent causality assessment

THE PROBLEM
Causality assessment is where reviewers disagree most. Three reasons this module targets:
1. Naranjo scores "don't know" as 0, the same as a neutral answer. A case with almost no
   information can look the same as a well-documented case.
2. Naranjo question 1 ("previous conclusive reports") is always 0 for a new or patented drug,
   so novel drugs are systematically under-scored.
3. Naranjo and WHO-UMC can disagree, and the reasons are rarely written down.

WHAT THIS MODULE DOES
- Answers every Naranjo question as YES / NO / UNKNOWN, with the narrative sentence behind each
  answer, instead of collapsing unknowns into 0.
- Reports the point score AND the range the score could reach once the unknowns are answered.
  A narrow range means the category is settled; a wide one means follow-up is needed first.
- Ranks follow-up questions by how much each answer could move the score, so the request to the
  reporter asks for the information that matters most.
- Applies WHO-UMC criteria explicitly (time, alternatives, dechallenge, rechallenge), including
  "Conditional/Unclassified" when essential data are missing.
- Flags when the two methods disagree, and when the drug is investigational (q1 effect).

The fact extraction below is still keyword-based (same limitation as inference_engine.py). The
value shown here is the structure of the assessment, which a trained model would fill in.
"""

import re
from typing import Any, Dict, List, Optional, Tuple

from data_pipeline import NARANJO_QUESTIONS, naranjo_category

# Naranjo scoring: (points if YES, points if NO). UNKNOWN = 0.
NARANJO_POINTS: Dict[str, Tuple[int, int]] = {
    "q1_previous_conclusive_reports": (1, 0),
    "q2_event_after_drug": (2, -1),
    "q3_improved_on_discontinuation_or_antagonist": (1, 0),
    "q4_reappeared_on_readministration": (2, -1),
    "q5_alternative_causes": (-1, 2),
    "q6_reaction_on_placebo": (-1, 1),
    "q7_toxic_drug_level": (1, 0),
    "q8_dose_response": (1, 0),
    "q9_similar_reaction_before": (1, 0),
    "q10_objective_evidence": (1, 0),
}

FOLLOW_UP_TEXT = {
    "q1_previous_conclusive_reports": "Check literature and the reference safety information for prior reports.",
    "q2_event_after_drug": "When did the drug start and when did the event begin (dates)?",
    "q3_improved_on_discontinuation_or_antagonist": "Was the drug stopped or the dose reduced, and did the event improve afterwards?",
    "q4_reappeared_on_readministration": "Was the drug restarted, and did the event come back?",
    "q5_alternative_causes": "Were other causes considered and tested for (underlying disease, other drugs, infection)?",
    "q6_reaction_on_placebo": "Is the patient in a blinded trial, and is unblinding warranted for this event?",
    "q7_toxic_drug_level": "Were drug levels measured, and were they above the therapeutic range?",
    "q8_dose_response": "Did the event change with a dose increase or decrease?",
    "q9_similar_reaction_before": "Has the patient had a similar reaction to this or a related drug before?",
    "q10_objective_evidence": "What lab, imaging or biopsy findings confirm the event?",
}

# Baseline cues (from the DEV cases) plus two added for the NOV cases. None were taken from the
# HELD-OUT narratives.
CONFOUNDER_CUES = ["marathon", "aspirin", "hypertension", "alcohol"]
RULED_OUT_CUES = ["workup was negative", "was negative", "were negative",
                  "not seen", "no biliary obstruction", "were normal", "no alcohol"]
WITHDRAWAL_CUES = ["discontinued", "stopped", "held", "withheld"]
IMPROVEMENT_CUES = ["resolution", "resolved", "improved", "improvement", "trended down",
                    "recovery", "recovered", "stable at discharge"]
NO_IMPROVEMENT_CUES = ["persisted", "did not improve", "no improvement", "worsened despite"]
OBJECTIVE_CUES = ["ct ", "ct confirmed", "ct demonstrated", "slit-lamp", "creatine kinase", "ice score",
                  "colonoscopy", "biopsy", "serum creatinine", "lipase was", "alt ", "bilirubin", "ultrasound"]
TEMPORAL_RE = re.compile(r"\b(after|post-infusion|into|had received|months after|weeks after|days after)\b")


def _sentences(narrative: str) -> List[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", narrative) if s.strip()]


def _find(sentences: List[str], cues: List[str]) -> Optional[str]:
    for s in sentences:
        low = s.lower()
        if any(c in low for c in cues):
            return s
    return None


def extract_answers(narrative: str, expectedness: str, investigational: bool,
                    start_date: str = "", onset_date: str = "") -> Dict[str, Dict[str, Any]]:
    sents = _sentences(narrative)
    text = narrative.lower()
    ans: Dict[str, Dict[str, Any]] = {q: {"answer": "UNKNOWN", "evidence": None} for q in NARANJO_QUESTIONS}

    if expectedness.lower().startswith("listed"):
        ans["q1_previous_conclusive_reports"] = {"answer": "YES", "evidence": f"Label: {expectedness}"}
    elif investigational:
        ans["q1_previous_conclusive_reports"] = {
            "answer": "NO", "evidence": "Investigational drug: no prior conclusive reports can exist yet"}

    if start_date and onset_date:
        # Structured dates take priority over narrative wording (ISO dates compare as strings).
        ans["q2_event_after_drug"] = {
            "answer": "YES" if onset_date >= start_date else "NO",
            "evidence": f"Structured dates: drug start {start_date}, event onset {onset_date}"}
    else:
        s = next((x for x in sents if TEMPORAL_RE.search(x.lower())), None)
        if s:
            ans["q2_event_after_drug"] = {"answer": "YES", "evidence": s}

    w = _find(sents, WITHDRAWAL_CUES)
    if w:
        if any(c in text for c in NO_IMPROVEMENT_CUES):
            ans["q3_improved_on_discontinuation_or_antagonist"] = {"answer": "NO", "evidence": w}
        elif any(c in text for c in IMPROVEMENT_CUES):
            ans["q3_improved_on_discontinuation_or_antagonist"] = {
                "answer": "YES", "evidence": _find(sents, IMPROVEMENT_CUES) or w}

    r = _find(sents, ["positive rechallenge", "recurred"])
    if r:
        ans["q4_reappeared_on_readministration"] = {"answer": "YES", "evidence": r}
    else:
        r = _find(sents, ["no recurrence on rechallenge", "negative rechallenge"])
        if r:
            ans["q4_reappeared_on_readministration"] = {"answer": "NO", "evidence": r}

    c = next((x for x in sents if any(
        re.search(r"\b" + cue, x.lower()) and not re.search(r"\bno\s+(\w+\s+){0,2}" + cue, x.lower())
        for cue in CONFOUNDER_CUES)), None)
    ro = _find(sents, RULED_OUT_CUES)
    if c:
        ans["q5_alternative_causes"] = {"answer": "YES", "evidence": c}
    elif ro:
        ans["q5_alternative_causes"] = {"answer": "NO", "evidence": ro}

    lvl = next((x for x in sents if re.search(r"trough of \d+.*above the target", x.lower())), None)
    if lvl:
        ans["q7_toxic_drug_level"] = {"answer": "YES", "evidence": lvl}

    obj = _find(sents, OBJECTIVE_CUES)
    if obj:
        ans["q10_objective_evidence"] = {"answer": "YES", "evidence": obj}
    return ans


# Items a reporter can usually answer; q6 (placebo), q8 (dose) and q9 (prior reaction) are rarely
# available, so they widen the full range without being realistic follow-up targets.
KEY_ITEMS = ["q2_event_after_drug", "q3_improved_on_discontinuation_or_antagonist",
             "q4_reappeared_on_readministration", "q5_alternative_causes", "q10_objective_evidence"]


def naranjo_with_range(ans: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    point, lo, hi, unknown = 0, 0, 0, []
    for q, (yes, no) in NARANJO_POINTS.items():
        a = ans[q]["answer"]
        if a == "YES":
            v = yes
            point, lo, hi = point + v, lo + v, hi + v
        elif a == "NO":
            v = no
            point, lo, hi = point + v, lo + v, hi + v
        else:
            lo += min(yes, no, 0)
            hi += max(yes, no, 0)
            unknown.append(q)
    klo = point + sum(min(*NARANJO_POINTS[q], 0) for q in KEY_ITEMS if ans[q]["answer"] == "UNKNOWN")
    khi = point + sum(max(*NARANJO_POINTS[q], 0) for q in KEY_ITEMS if ans[q]["answer"] == "UNKNOWN")
    return {"score": point, "category": naranjo_category(point),
            "range_if_unknowns_answered": [lo, hi],
            "range_if_key_items_answered": [klo, khi],
            "category_range": sorted({naranjo_category(lo), naranjo_category(point), naranjo_category(hi)},
                                     key=["Doubtful", "Possible", "Probable", "Definite"].index),
            "unknown_questions": unknown,
            "settled": naranjo_category(klo) == naranjo_category(khi)}


def follow_up_questions(ans: Dict[str, Dict[str, Any]], top: int = 3) -> List[Dict[str, Any]]:
    swings = []
    for q, (yes, no) in NARANJO_POINTS.items():
        if ans[q]["answer"] == "UNKNOWN" and q in KEY_ITEMS + ["q7_toxic_drug_level"]:
            swings.append((max(yes, no, 0) - min(yes, no, 0), q))
    swings.sort(key=lambda x: (-x[0], NARANJO_QUESTIONS.index(x[1])))
    return [{"question": FOLLOW_UP_TEXT[q], "naranjo_item": q, "score_swing": sw} for sw, q in swings[:top]]


def who_umc(ans: Dict[str, Dict[str, Any]], narrative: str) -> Dict[str, Any]:
    t = ans["q2_event_after_drug"]["answer"]
    alt = ans["q5_alternative_causes"]["answer"]
    de = ans["q3_improved_on_discontinuation_or_antagonist"]["answer"]
    re_ = ans["q4_reappeared_on_readministration"]["answer"]
    single_dose = bool(re.search(r"single (infusion|dose)", narrative.lower()))
    recovered = any(c in narrative.lower() for c in IMPROVEMENT_CUES)
    criteria = {"plausible_time_relationship": t, "alternative_explanation": alt,
                "dechallenge_positive": de, "rechallenge_positive": re_}
    if t == "UNKNOWN":
        cat, why = "Conditional/Unclassified", "time relationship not documented; more data essential"
    elif t == "NO":
        cat, why = "Unlikely", "time relationship improbable"
    elif alt == "YES":
        cat, why = "Possible", "a plausible alternative cause is documented"
    elif de == "YES" and re_ == "YES":
        cat, why = "Certain", "positive dechallenge and rechallenge, no alternative documented"
    elif de == "YES" or (single_dose and recovered):
        cat = "Probable"
        why = ("single-dose product: dechallenge not possible, course consistent" if de != "YES"
               else "positive dechallenge, no alternative documented")
        if alt == "UNKNOWN":
            why += "; alternatives not explicitly excluded (reviewer to confirm)"
    else:
        cat, why = "Possible", "dechallenge information lacking or unclear"
    return {"category": cat, "rationale": why, "criteria": criteria}


AGREEMENT = {"Definite": {"Certain"}, "Probable": {"Probable"}, "Possible": {"Possible"},
             "Doubtful": {"Unlikely", "Unassessable/Unclassifiable"}}


def assess(case_id: str, narrative: str, expectedness: str, investigational: bool,
           start_date: str = "", onset_date: str = "") -> Dict[str, Any]:
    ans = extract_answers(narrative, expectedness, investigational, start_date, onset_date)
    nar = naranjo_with_range(ans)
    who = who_umc(ans, narrative)
    flags = []
    if who["category"] not in AGREEMENT.get(nar["category"], set()):
        flags.append(f"Methods disagree: Naranjo {nar['category']} vs WHO-UMC {who['category']} - physician to adjudicate")
    if not nar["settled"]:
        klo, khi = nar["range_if_key_items_answered"]
        flags.append(f"Naranjo category not settled: key missing items could move it from "
                     f"{naranjo_category(klo)} to {naranjo_category(khi)} - see follow-up questions")
    if investigational:
        flags.append("Investigational drug: Naranjo q1 cannot score; WHO-UMC weighs this less")
    return {"case_id": case_id, "naranjo": nar, "who_umc": who,
            "answers": ans, "follow_up_questions": follow_up_questions(ans), "flags": flags}


def run(synthetic_cases, structured_cases, rsi) -> Dict[str, Any]:
    from data_pipeline import gold_naranjo_score
    rows = []
    for c in synthetic_cases:
        inv = c["suspect_drug"].upper().startswith("PVX")
        r = assess(c["case_id"], c["raw_narrative"], c["gold"]["label_expectedness"], inv)
        gold = gold_naranjo_score(c)
        r["reference"] = {"naranjo_score": gold, "naranjo_category": naranjo_category(gold),
                          "who_umc": c["gold"]["who_umc"], "split": c["split"]}
        r["agrees_with_reference"] = {
            "naranjo_category": r["naranjo"]["category"] == naranjo_category(gold),
            "reference_score_inside_range": r["naranjo"]["range_if_unknowns_answered"][0] <= gold
            <= r["naranjo"]["range_if_unknowns_answered"][1],
            "who_umc": r["who_umc"]["category"] == c["gold"]["who_umc"]}
        rows.append(r)
    for c in structured_cases:
        if not c["narrative"] or c["case_id"] in ("NOV-005",):
            continue
        listed = c["coded_event_pt"] in rsi.get(c["suspect_drug"], [])
        rows.append(assess(c["case_id"], c["narrative"], "Listed (RSI)" if listed else "Unexpected", True,
                           c.get("drug_start_date", ""), c.get("event_onset_date", "")))

    ref = [r for r in rows if "reference" in r]

    def frac(key, split):
        sub = [r for r in ref if r["reference"]["split"] == split]
        return f"{sum(r['agrees_with_reference'][key] for r in sub)}/{len(sub)}"

    summary = {s: {"naranjo_category_matches_reference": frac("naranjo_category", s),
                   "reference_score_within_reported_range": frac("reference_score_inside_range", s),
                   "who_umc_matches_reference": frac("who_umc", s)} for s in ("dev", "held_out")}
    return {"summary": summary, "cases": rows}


if __name__ == "__main__":
    import json
    from data_pipeline import SYNTHETIC_CASES
    from novel_drug_cases import STRUCTURED_CASES, REFERENCE_SAFETY_INFO
    out = run(SYNTHETIC_CASES, STRUCTURED_CASES, REFERENCE_SAFETY_INFO)
    print(json.dumps(out["summary"], indent=2))
    for r in out["cases"]:
        n = r["naranjo"]
        print(f"{r['case_id']:8} Naranjo {n['score']:>3} {n['category']:9} range {n['range_if_unknowns_answered']} "
              f"WHO {r['who_umc']['category']:25} ref={r.get('reference', {}).get('naranjo_score', '-')}/"
              f"{r.get('reference', {}).get('who_umc', '-')} flags={len(r['flags'])}")
