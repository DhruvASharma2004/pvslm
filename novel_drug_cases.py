#!/usr/bin/env python3
"""
PV-SLM concept prototype
Module 5: Structured synthetic cases for the novel-drug, causality and QC modules

IMPORTANT
- Every case is SYNTHETIC, written for this demo. None are real patients.
- PVX-101 (oral Factor XIa inhibitor) and PVX-202 (GLP-1 receptor agonist) are FICTIONAL
  investigational compounds.
- Several cases contain DELIBERATE errors (a duplicate, a mis-coded seriousness, an impossible
  date, a missing reporter) so the QC module has something real to catch. Each planted error is
  listed in "planted_issues" so the QC results can be scored.
- MedDRA terms are given as Preferred Term names only; codes must come from a licensed MedDRA
  browser.
"""

from typing import Any, Dict, List

# Fictional Investigator's Brochure reference safety information (RSI) for the demo compounds.
REFERENCE_SAFETY_INFO: Dict[str, List[str]] = {
    "PVX-101": ["Epistaxis", "Gingival bleeding", "Contusion", "Haematuria"],
    "PVX-202": ["Nausea", "Vomiting", "Diarrhoea", "Decreased appetite"],
}

STRUCTURED_CASES: List[Dict[str, Any]] = [
    {
        "case_id": "NOV-001",
        "report_type": "Clinical trial (SAE)",
        "receipt_date": "2026-11-20",
        "patient": {"age": 58, "sex": "F", "initials": "R.K."},
        "reporter": {"type": "Investigator", "country": "IN"},
        "suspect_drug": "PVX-101",
        "drug_start_date": "2026-09-02",
        "event_onset_date": "2026-11-14",
        "coded_event_pt": "Acute hepatic failure",
        "coded_serious": True,
        "coded_seriousness_criteria": ["Life-threatening", "Hospitalisation"],
        "coded_expectedness": "Unexpected",
        "narrative": (
            "A 58-year-old female in a Phase 2 trial had received PVX-101 for 10 weeks when she "
            "developed jaundice, fatigue and confusion. Labs showed ALT 1,240 U/L (31 x ULN), total "
            "bilirubin 6.8 mg/dL (5.8 x ULN), alkaline phosphatase 1.4 x ULN and INR 2.3. Hepatitis A, B, "
            "C and E serologies were negative, there was no alcohol use and abdominal ultrasound showed no "
            "biliary obstruction. She was admitted with acute hepatic failure, considered life-threatening. "
            "PVX-101 was discontinued and bilirubin improved over 3 weeks."
        ),
        "planted_issues": [],
    },
    {
        "case_id": "NOV-002",
        "report_type": "Clinical trial (SAE)",
        "receipt_date": "2026-11-18",
        "patient": {"age": 77, "sex": "M", "initials": "J.D."},
        "reporter": {"type": "Investigator", "country": "US"},
        "suspect_drug": "PVX-101",
        "drug_start_date": "2026-08-11",
        "event_onset_date": "2026-11-15",
        "coded_event_pt": "Cerebral haemorrhage",
        "coded_serious": True,
        "coded_seriousness_criteria": ["Hospitalisation", "Medically important"],
        "coded_expectedness": "Unexpected",
        "narrative": (
            "A 77-year-old male with atrial fibrillation and long-standing hypertension was receiving "
            "PVX-101 100 mg twice daily. Three months after starting treatment he developed acute "
            "headache and vomiting. Head CT confirmed a left lobar intracerebral hemorrhage. Blood pressure "
            "on arrival was 196/104 mmHg. He was admitted to the stroke unit and study drug was withheld; "
            "he was stable at discharge."
        ),
        "planted_issues": [],
    },
    {
        # Same patient and event as NOV-002, reported separately by the treating hospital.
        "case_id": "NOV-003",
        "report_type": "Spontaneous (hospital)",
        "receipt_date": "2026-11-19",
        "patient": {"age": 77, "sex": "M", "initials": ""},
        "reporter": {"type": "Physician", "country": "US"},
        "suspect_drug": "PVX-101",
        "drug_start_date": "",
        "event_onset_date": "2026-11-15",
        "coded_event_pt": "Cerebral haemorrhage",
        "coded_serious": True,
        "coded_seriousness_criteria": ["Hospitalisation"],
        "coded_expectedness": "Unexpected",
        "narrative": (
            "77 year old man on study drug PVX-101 admitted to stroke unit with intracerebral hemorrhage "
            "(left lobar) on CT after sudden headache and vomiting. BP 196/104 at presentation. Study drug "
            "held."
        ),
        "planted_issues": ["duplicate of NOV-002"],
    },
    {
        "case_id": "NOV-004",
        "report_type": "Spontaneous (consumer)",
        "receipt_date": "2026-11-12",
        "patient": {"age": 69, "sex": "F", "initials": "M.S."},
        "reporter": {"type": "Consumer", "country": "GB"},
        "suspect_drug": "PVX-202",
        "drug_start_date": "2026-10-20",
        "event_onset_date": "2026-10-03",
        "coded_event_pt": "Vomiting",
        "coded_serious": False,
        "coded_seriousness_criteria": [],
        "coded_expectedness": "Expected",
        "narrative": (
            "Daughter reports that her 69-year-old mother on PVX-202 had persistent vomiting for several "
            "days, became severely dehydrated and died at home before she could be taken to hospital."
        ),
        "planted_issues": ["fatal outcome coded non-serious", "event onset before drug start"],
    },
    {
        "case_id": "NOV-005",
        "report_type": "Spontaneous (social media)",
        "receipt_date": "2026-11-21",
        "patient": {"age": None, "sex": "", "initials": ""},
        "reporter": {"type": "", "country": ""},
        "suspect_drug": "PVX-202",
        "drug_start_date": "",
        "event_onset_date": "",
        "coded_event_pt": "Nausea",
        "coded_serious": False,
        "coded_seriousness_criteria": [],
        "coded_expectedness": "Expected",
        "narrative": "Anonymous post: someone said PVX-202 makes people feel sick.",
        "planted_issues": ["no identifiable patient or reporter - not a valid ICSR"],
    },
    {
        "case_id": "NOV-006",
        "report_type": "Clinical trial (SAE)",
        "receipt_date": "2026-11-10",
        "patient": {"age": 63, "sex": "M", "initials": "A.P."},
        "reporter": {"type": "Investigator", "country": "DE"},
        "suspect_drug": "PVX-202",
        "drug_start_date": "2026-07-01",
        "event_onset_date": "2026-11-06",
        "coded_event_pt": "Pancreatitis acute",
        "coded_serious": True,
        "coded_seriousness_criteria": ["Hospitalisation"],
        "coded_expectedness": "Unexpected",
        "narrative": (
            "A 63-year-old male receiving PVX-202 developed severe epigastric pain radiating to the back. "
            "Serum lipase was 1,850 U/L (12 x ULN) and CT showed peripancreatic stranding consistent with "
            "acute pancreatitis. Gallstones were not seen on ultrasound and triglycerides were normal. He "
            "was admitted, PVX-202 was stopped and he recovered over 6 days."
        ),
        # Received 2026-11-10 and still unsubmitted: the 15-day clock ran out on 2026-11-25.
        "planted_issues": ["expedited report overdue at the QC date (2026-11-27)"],
    },
]
