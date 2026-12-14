"""
Seriousness from free text, v2 (ICH E2A criteria that a narrative can state: death, life-threatening,
hospitalisation, disability). Developed on VAERS 2023 reports outside the test sets; see
benchmark/spontaneous_v2_protocol.md. The v1 rules in inference_engine.RuleBasedBaseline are unchanged.

A report's form can tick "hospitalised" without the text saying so; text rules cannot see that.
"""

import re

RULES = {
    "Death": r"\b(died|death|fatal|passed away|deceased|demise)\b",
    "Life-threatening": r"life[- ]threatening|vasopressor|norepinephrine|intubat|mechanical ventilation|ventilator|"
                        r"\bcode blue\b|cardiac arrest|resuscitat|\bcpr\b",
    "Hospitalisation": r"\b(hospitali[sz](ed|ation|ations)|admitted|admission|inpatient|in-patient|"
                       r"\bicu\b|intensive care|stayed (at|in) the hospital|(was|were|is|been) in (the )?hospital|"
                       r"discharged|\bdc'?d\b|discharge date|hospice)",
    "Disability": r"persistent disability|permanent disability|permanently disabled|paraly[sz](ed|is)|"
                  r"unable to (walk|work) (since|for)",
}
NOT_HOSPITAL = re.compile(r"\b(no|not|without|denies|denied)\b[^.;]{0,25}\b(hospitali|admitted|admission)", re.I)


def seriousness(text):
    t = text.lower()
    out = []
    for name, pat in RULES.items():
        if re.search(pat, t):
            if name == "Hospitalisation" and NOT_HOSPITAL.search(t) and not re.search(r"hospitali[sz]ed for|was admitted", t):
                continue
            out.append(name)
    return out
