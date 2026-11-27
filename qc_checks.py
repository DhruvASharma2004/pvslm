#!/usr/bin/env python3
"""
PV-SLM concept prototype
Module 8: Automated quality control (QC) of processed cases

THE PROBLEM
Case QC is usually a second person re-reading every case. It is slow, and the errors that matter
(a death coded as non-serious, a duplicate counted twice, a late expedited report) are the ones a
tired reviewer misses.

WHAT THIS MODULE DOES
Runs deterministic checks on every processed case and lists findings by severity, so the human QC
reviewer starts from the problems instead of from page one. Checks:
  1. Validity      - ICH E2D minimum criteria: identifiable patient, identifiable reporter,
                     suspect drug, adverse event. Missing any one = not a valid ICSR.
  2. Dates         - event onset not before drug start; receipt not before onset.
  3. Seriousness   - criteria implied by the narrative (death, life-threatening, hospitalisation)
                     but missing from the coded case.
  4. Coding        - the coded event term (or a known synonym) actually appears in the narrative.
  5. Expectedness  - coded expectedness agrees with the reference safety information.
  6. Duplicates    - same drug, event, sex, age (+/- 1 year) and onset date (+/- 3 days), or very
                     similar narrative text.
  7. Reporting clock - ICH E2A: fatal or life-threatening unexpected ADRs in clinical trials within
                     7 calendar days; other serious unexpected within 15. Day 0 = receipt date.
                     Real timelines depend on jurisdiction and report type.
  8. Record integrity - recompute each record's SHA-256 so any later edit is detectable.

These are rules, not a model. They are cheap, explainable, and the right first layer; a model
would add judgement-based checks (e.g. "is this narrative clinically coherent?").
"""

import copy
import hashlib
import json
import re
from datetime import date, timedelta
from typing import Any, Dict, List, Optional

# Coded PT -> words that should appear in the narrative (demo synonyms, not MedDRA LLTs).
PT_SYNONYMS = {
    "Acute hepatic failure": ["hepatic failure", "liver failure"],
    "Cerebral haemorrhage": ["intracerebral hemorrhage", "intracerebral haemorrhage", "cerebral haemorrhage"],
    "Vomiting": ["vomiting"],
    "Nausea": ["nausea", "feel sick"],
    "Pancreatitis acute": ["acute pancreatitis", "pancreatitis"],
}

SEVERITY_ORDER = {"CRITICAL": 0, "MAJOR": 1, "MINOR": 2}


def _d(s: str) -> Optional[date]:
    return date.fromisoformat(s) if s else None


def _finding(case_id: str, check: str, severity: str, detail: str) -> Dict[str, str]:
    return {"case_id": case_id, "check": check, "severity": severity, "detail": detail}


def check_validity(c) -> List[Dict[str, str]]:
    p, r = c["patient"], c["reporter"]
    missing = []
    if not (p.get("age") or p.get("sex") or p.get("initials")):
        missing.append("identifiable patient")
    if not (r.get("type") or r.get("country")):
        missing.append("identifiable reporter")
    if not c.get("suspect_drug"):
        missing.append("suspect drug")
    if not c.get("coded_event_pt"):
        missing.append("adverse event")
    if missing:
        return [_finding(c["case_id"], "validity", "CRITICAL",
                         "Not a valid ICSR - missing " + ", ".join(missing) + ". Do not submit; seek follow-up.")]
    return []


def check_dates(c) -> List[Dict[str, str]]:
    out = []
    start, onset, receipt = _d(c.get("drug_start_date")), _d(c.get("event_onset_date")), _d(c.get("receipt_date"))
    if start and onset and onset < start:
        out.append(_finding(c["case_id"], "dates", "MAJOR",
                            f"Event onset {onset} is before drug start {start}. Likely a data-entry error; "
                            "if real, causality changes to Unlikely."))
    if onset and receipt and receipt < onset:
        out.append(_finding(c["case_id"], "dates", "MAJOR", f"Receipt {receipt} is before onset {onset}."))
    if not start and c["patient"].get("age"):
        out.append(_finding(c["case_id"], "dates", "MINOR", "Drug start date missing - request at follow-up."))
    return out


def check_seriousness(c) -> List[Dict[str, str]]:
    text = c["narrative"].lower()
    implied = []
    if re.search(r"\b(died|death|fatal)\b", text):
        implied.append("Death")
    if "life-threatening" in text:
        implied.append("Life-threatening")
    if re.search(r"\b(admitted|hospitali[sz]ed)\b", text):
        implied.append("Hospitalisation")
    missing = [x for x in implied if x not in c["coded_seriousness_criteria"]]
    out = []
    if implied and not c["coded_serious"]:
        out.append(_finding(c["case_id"], "seriousness", "CRITICAL",
                            f"Narrative implies {', '.join(implied)} but case is coded NON-SERIOUS. "
                            "Recode; this may change the reporting timeline."))
    elif missing:
        out.append(_finding(c["case_id"], "seriousness", "MINOR",
                            f"Criteria in narrative but not coded: {', '.join(missing)}."))
    return out


def check_coding(c) -> List[Dict[str, str]]:
    syn = PT_SYNONYMS.get(c["coded_event_pt"], [c["coded_event_pt"].lower()])
    if not any(s in c["narrative"].lower() for s in syn):
        return [_finding(c["case_id"], "coding", "MAJOR",
                         f"Coded term '{c['coded_event_pt']}' is not supported by the narrative wording.")]
    return []


def check_expectedness(c, rsi) -> List[Dict[str, str]]:
    listed = c["coded_event_pt"] in rsi.get(c["suspect_drug"], [])
    coded_expected = c["coded_expectedness"].lower().startswith("expected")
    if listed != coded_expected:
        return [_finding(c["case_id"], "expectedness", "MAJOR",
                         f"Coded '{c['coded_expectedness']}' but the event is "
                         f"{'listed' if listed else 'not listed'} in the reference safety information.")]
    return []


def _tokens(s: str) -> set:
    return set(re.findall(r"[a-z]{4,}", s.lower()))


def check_duplicates(cases) -> List[Dict[str, str]]:
    out = []
    for i, a in enumerate(cases):
        for b in cases[i + 1:]:
            if a["suspect_drug"] != b["suspect_drug"] or a["coded_event_pt"] != b["coded_event_pt"]:
                continue
            reasons = []
            aa, ba = a["patient"].get("age"), b["patient"].get("age")
            if aa and ba and abs(aa - ba) <= 1:
                reasons.append("age")
            if a["patient"].get("sex") and a["patient"].get("sex") == b["patient"].get("sex"):
                reasons.append("sex")
            ao, bo = _d(a.get("event_onset_date")), _d(b.get("event_onset_date"))
            if ao and bo and abs((ao - bo).days) <= 3:
                reasons.append("onset date")
            ta, tb = _tokens(a["narrative"]), _tokens(b["narrative"])
            jac = len(ta & tb) / len(ta | tb) if ta | tb else 0
            if jac >= 0.3:
                reasons.append(f"narrative overlap {jac:.0%}")
            if len(reasons) >= 3:
                out.append(_finding(b["case_id"], "duplicate", "MAJOR",
                                    f"Probable duplicate of {a['case_id']} (same drug and event; matching "
                                    f"{', '.join(reasons)}). Merge before counting toward a signal."))
    return out


def reporting_clock(c, rsi, as_of: date) -> Optional[Dict[str, Any]]:
    serious = c["coded_serious"]
    unexpected = c["coded_event_pt"] not in rsi.get(c["suspect_drug"], [])
    # Use the corrected seriousness if the narrative implies it (QC overrides the coded value).
    if re.search(r"\b(died|death|fatal)\b", c["narrative"].lower()):
        serious = True
    if not (serious and unexpected) or not c.get("receipt_date"):
        return None
    fatal_lt = bool(re.search(r"\b(died|death|fatal)\b|life-threatening", c["narrative"].lower()))
    days = 7 if (fatal_lt and c["report_type"].startswith("Clinical trial")) else 15
    due = _d(c["receipt_date"]) + timedelta(days=days)
    return {"case_id": c["case_id"], "rule": f"{days}-day expedited (serious, unexpected"
            f"{', fatal/life-threatening, clinical trial' if days == 7 else ''})",
            "receipt": c["receipt_date"], "due": due.isoformat(), "days_left": (due - as_of).days}


def verify_integrity(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for r in records:
        body = {k: v for k, v in r.items() if k != "integrity"}
        ok = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest() == r["integrity"]["sha256"]
        out.append({"case_id": r["case_id"], "hash_matches": ok})
    return out


def run(structured_cases, rsi, baseline_records, as_of: str) -> Dict[str, Any]:
    as_of_d = date.fromisoformat(as_of)
    findings: List[Dict[str, str]] = []
    clocks = []
    for c in structured_cases:
        v = check_validity(c)
        findings += v
        if v:
            continue  # an invalid case is not processed further
        findings += check_dates(c) + check_seriousness(c) + check_coding(c) + check_expectedness(c, rsi)
        clk = reporting_clock(c, rsi, as_of_d)
        if clk:
            clocks.append(clk)
    findings += check_duplicates([c for c in structured_cases if not check_validity(c)])
    for clk in clocks:
        if clk["days_left"] < 0:
            findings.insert(0, _finding(clk["case_id"], "reporting clock", "CRITICAL",
                                        f"{clk['rule']} was due {clk['due']} - OVERDUE by {-clk['days_left']} days."))
        elif clk["days_left"] <= 2:
            findings.insert(0, _finding(clk["case_id"], "reporting clock", "MAJOR",
                                        f"{clk['rule']} due {clk['due']} - {clk['days_left']} days left."))
    findings.sort(key=lambda f: (SEVERITY_ORDER[f["severity"]], f["case_id"]))

    # Integrity: verify the untouched baseline records, then show that a silent edit is caught.
    tampered = copy.deepcopy(baseline_records[0])
    tampered["seriousness"]["is_serious"] = not tampered["seriousness"]["is_serious"]
    integrity = {"original_records": verify_integrity(baseline_records),
                 "tamper_demo": verify_integrity([tampered])[0] | {"edit": "seriousness flipped after signing"}}

    # Score against the planted issues.
    planted = {c["case_id"]: c["planted_issues"] for c in structured_cases if c["planted_issues"]}
    caught = {cid: sorted({f["check"] for f in findings if f["case_id"] == cid}) for cid in planted}
    return {"as_of": as_of, "findings": findings, "reporting_clocks": clocks, "integrity": integrity,
            "planted_issue_recall": {cid: {"planted": planted[cid], "checks_that_fired": caught[cid]}
                                     for cid in planted},
            "false_alarms_on_clean_cases": [f for f in findings if f["case_id"] not in planted
                                            and f["check"] not in ("reporting clock",)]}


if __name__ == "__main__":
    from data_pipeline import SYNTHETIC_CASES
    from inference_engine import RuleBasedBaseline
    from novel_drug_cases import STRUCTURED_CASES, REFERENCE_SAFETY_INFO
    recs = [RuleBasedBaseline().predict(c) for c in SYNTHETIC_CASES]
    out = run(STRUCTURED_CASES, REFERENCE_SAFETY_INFO, recs, "2026-11-27")
    for f in out["findings"]:
        print(f"[{f['severity']:8}] {f['case_id']} {f['check']:15} {f['detail']}")
    print(json.dumps({k: out[k] for k in ("reporting_clocks", "planted_issue_recall", "false_alarms_on_clean_cases")}, indent=2))
    print(out["integrity"]["tamper_demo"], all(r["hash_matches"] for r in out["integrity"]["original_records"]))
