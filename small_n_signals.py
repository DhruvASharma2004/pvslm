#!/usr/bin/env python3
"""
PV-SLM concept prototype
Module 6: Signal detection when there are only one or two cases (novel / patented drugs)

THE PROBLEM
Standard disproportionality (PRR, ROR, BCPNN IC; see model_architecture.py) needs reports.
Most organisations also require at least 3 cases before a drug-event pair can flag. For a new
drug with little exposure, the first 1-2 cases of a serious reaction are exactly the ones that
matter, and these methods either cannot compute a stable estimate or are designed not to flag.

WHAT THIS MODULE DOES INSTEAD (four independent lenses, reported side by side)
1. Standard disproportionality, shown so the reviewer sees why it fails at n = 1-2.
2. Observed vs expected (O/E) against exposure and a background rate, with an exact Poisson
   test and exact 95% confidence interval. Works with n = 1. This is the usual approach in
   clinical development, where exposure (patient-years) is known.
3. A Bayesian estimate that can borrow strength from the drug class (gamma-Poisson). With no
   class information the prior is weak; with a known class effect the prior says so. The prior
   is an explicit, reviewable assumption, not a hidden one.
4. Single-case rules: some events are so rare and so often drug-induced that one well-documented
   case is a signal by itself.
   - Designated Medical Events (EMA concept; the subset below is ILLUSTRATIVE, the current EMA DME
     list must be used in practice).
   - Hy's law for drug-induced liver injury: ALT or AST > 3 x ULN with total bilirubin > 2 x ULN,
     without initial cholestasis (ALP < 2 x ULN) and no better explanation. FDA guidance (2009)
     treats even a single Hy's law case in a clinical trial as a serious concern.

None of these replaces a safety physician. The output is a triage decision with reasons:
  "evaluate now", "monitor - watch for next case", or "routine".

BACKGROUND RATES used in the demo are ILLUSTRATIVE PLACEHOLDERS, not sourced epidemiology.
A real system must use background incidence for the trial population (age, sex, disease).
"""

import math
import re
from typing import Any, Dict, List, Optional

from model_architecture import disproportionality

# Illustrative subset only. Confirm against the current EMA Designated Medical Events list.
DESIGNATED_MEDICAL_EVENTS_SUBSET = {
    "Stevens-Johnson syndrome", "Toxic epidermal necrolysis", "Agranulocytosis",
    "Aplastic anaemia", "Acute hepatic failure", "Hepatic failure", "Torsade de pointes",
    "Anaphylactic shock", "Progressive multifocal leukoencephalopathy",
}


# ----------------------------------------------------------------------------------------------
# Exact Poisson machinery (standard library only)
# ----------------------------------------------------------------------------------------------
def poisson_cdf(k: int, lam: float) -> float:
    """P(X <= k) for X ~ Poisson(lam)."""
    if k < 0:
        return 0.0
    term = math.exp(-lam)
    total = term
    for i in range(1, k + 1):
        term *= lam / i
        total += term
    return min(total, 1.0)


def poisson_upper_tail(k: int, lam: float) -> float:
    """P(X >= k)."""
    return 1.0 - poisson_cdf(k - 1, lam)


def _bisect(f, lo: float, hi: float, iters: int = 200) -> float:
    for _ in range(iters):
        mid = (lo + hi) / 2
        if f(mid) > 0:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def exact_poisson_ci(k: int, alpha: float = 0.05) -> tuple:
    """Exact (Garwood) confidence interval for a Poisson mean given k observed events."""
    lower = 0.0 if k == 0 else _bisect(lambda m: poisson_upper_tail(k, m) - alpha / 2, 0.0, k + 50)
    upper = _bisect(lambda m: (alpha / 2) - poisson_cdf(k, m), 0.0, k * 5 + 50)
    return lower, upper


def observed_vs_expected(observed: int, exposure_patient_years: float,
                         background_rate_per_100k_py: float) -> Dict[str, Any]:
    expected = exposure_patient_years * background_rate_per_100k_py / 100_000
    lo, hi = exact_poisson_ci(observed)
    return {
        "observed": observed,
        "expected": round(expected, 4),
        "oe_ratio": round(observed / expected, 1) if expected > 0 else None,
        "oe_95ci": [round(lo / expected, 1), round(hi / expected, 1)] if expected > 0 else None,
        "p_value_one_sided": round(poisson_upper_tail(observed, expected), 4),
    }


# ----------------------------------------------------------------------------------------------
# Gamma-Poisson posterior for the rate ratio, with an optional class prior
# ----------------------------------------------------------------------------------------------
def _gammainc_lower_regularized(a: float, x: float) -> float:
    """P(a, x), Numerical Recipes series / continued fraction."""
    if x <= 0:
        return 0.0
    gln = math.lgamma(a)
    if x < a + 1:
        ap, s, d = a, 1.0 / a, 1.0 / a
        for _ in range(500):
            ap += 1
            d *= x / ap
            s += d
            if abs(d) < abs(s) * 1e-14:
                break
        return s * math.exp(-x + a * math.log(x) - gln)
    b = x + 1 - a
    c = 1 / 1e-300
    d = 1 / b
    h = d
    for i in range(1, 500):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = 1e-300 if abs(d) < 1e-300 else d
        c = b + an / c
        c = 1e-300 if abs(c) < 1e-300 else c
        d = 1 / d
        delta = d * c
        h *= delta
        if abs(delta - 1) < 1e-14:
            break
    return 1.0 - math.exp(-x + a * math.log(x) - gln) * h


def gamma_quantile(p: float, shape: float, rate: float) -> float:
    return _bisect(lambda x: _gammainc_lower_regularized(shape, x * rate) - p, 0.0, 1e4)


def bayesian_rate_ratio(observed: int, expected: float, prior_mean_rr: float = 1.0,
                        prior_weight: float = 0.5) -> Dict[str, Any]:
    """Posterior for the rate ratio RR, with observed ~ Poisson(RR * expected).

    Prior RR ~ Gamma(shape = prior_mean_rr * prior_weight, rate = prior_weight).
    prior_weight acts like "expected cases' worth" of prior information: 0.5 is weak; a class
    prior built on large data can justify more, but that is a reviewer decision.
    """
    shape = prior_mean_rr * prior_weight + observed
    rate = prior_weight + expected
    return {
        "prior": {"mean_rr": prior_mean_rr, "weight": prior_weight},
        "posterior_mean_rr": round(shape / rate, 1),
        "posterior_rr_05": round(gamma_quantile(0.05, shape, rate), 2),
        "posterior_rr_95": round(gamma_quantile(0.95, shape, rate), 1),
        "prob_rr_above_1": round(1 - _gammainc_lower_regularized(shape, rate * 1.0), 3),
        "prob_rr_above_2": round(1 - _gammainc_lower_regularized(shape, rate * 2.0), 3),
    }


# ----------------------------------------------------------------------------------------------
# Single-case rules
# ----------------------------------------------------------------------------------------------
def _xuln(text: str, analyte: str) -> Optional[float]:
    m = re.search(analyte + r"[^;]{0,40}?\(?\s*([\d.]+)\s*x\s*ULN", text, re.IGNORECASE)
    return float(m.group(1)) if m else None


def hys_law(narrative: str) -> Dict[str, Any]:
    alt = _xuln(narrative, r"\bALT\b") or _xuln(narrative, r"\bAST\b")
    bili = _xuln(narrative, r"bilirubin")
    alp = _xuln(narrative, r"alkaline phosphatase")
    other_cause_excluded = bool(re.search(r"serologies were negative|no biliary obstruction", narrative, re.I))
    met = (alt is not None and alt > 3 and bili is not None and bili > 2
           and (alp is None or alp < 2))
    return {"alt_or_ast_xuln": alt, "bilirubin_xuln": bili, "alp_xuln": alp,
            "biochemical_criteria_met": met, "other_causes_documented_excluded": other_cause_excluded,
            "potential_hys_law_case": met and other_cause_excluded}


# ----------------------------------------------------------------------------------------------
# Triage
# ----------------------------------------------------------------------------------------------
def assess(scenario: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"scenario": scenario["name"], "drug": scenario["drug"],
                           "event": scenario["event"], "cases": scenario["observed"]}
    reasons_now, reasons_monitor = [], []

    if "faers" in scenario:
        f = scenario["faers"]
        d = disproportionality(scenario["observed"], f["n_drug"], f["n_event"], f["n_total"])
        if scenario["observed"] < 3 and d["ic"] > 0:
            d["why_it_fails_here"] = (f"PRR is {d['prr']} but rests on {scenario['observed']} reports; the "
                                      "3-case rule blocks a flag and BCPNN shrinkage pulls IC025 below zero.")
        elif d["ic"] <= 0:
            d["note"] = "No disproportionality: the event is common in the whole database."
        out["standard_disproportionality"] = d

    if "exposure_py" in scenario:
        oe = observed_vs_expected(scenario["observed"], scenario["exposure_py"],
                                  scenario["background_per_100k_py"])
        oe["background_rate_note"] = "ILLUSTRATIVE placeholder, not sourced epidemiology"
        out["observed_vs_expected"] = oe
        expected = oe["expected"]
        if oe["p_value_one_sided"] < 0.01:
            reasons_now.append(f"O/E: {scenario['observed']} observed vs {expected} expected "
                               f"(exact p = {oe['p_value_one_sided']})")
        elif oe["p_value_one_sided"] < 0.10:
            reasons_monitor.append(f"O/E suggestive (exact p = {oe['p_value_one_sided']})")
        prior = scenario.get("class_prior", {"mean_rr": 1.0, "weight": 0.5, "source": "none (weak prior)"})
        b = bayesian_rate_ratio(scenario["observed"], expected, prior["mean_rr"], prior["weight"])
        b["prior"]["source"] = prior["source"]
        out["bayesian"] = b
        if b["prob_rr_above_2"] > 0.9:
            if scenario.get("expected_per_label"):
                out["bayesian"]["interpretation"] = ("Rate likely raised, consistent with the class prior, "
                                                     "but the event is already labelled: known risk, not a new signal.")
            else:
                reasons_monitor.append(f"Bayesian: P(rate ratio > 2) = {b['prob_rr_above_2']} and event not labelled")

    if "comparator" in scenario:
        c = scenario["comparator"]
        # Conditional exact test: with equal exposure, cases split ~ Binomial(n, 0.5) under H0.
        n = scenario["observed"] + c["cases"]
        share = c["exposure_py"] / (c["exposure_py"] + scenario["exposure_py"])
        p = sum(math.comb(n, k) * (1 - share) ** k * share ** (n - k)
                for k in range(scenario["observed"], n + 1))
        out["randomised_comparison"] = {"drug_cases": scenario["observed"], "comparator_cases": c["cases"],
                                        "comparator": c["name"], "exact_p_one_sided": round(p, 3)}
        if p >= 0.10:
            reasons_monitor.append(f"vs {c['name']}: {scenario['observed']} vs {c['cases']} "
                                   f"(exact p = {round(p, 2)}) - imbalance not yet distinguishable from chance")

    if scenario["event"] in DESIGNATED_MEDICAL_EVENTS_SUBSET:
        out["designated_medical_event"] = True
        reasons_now.append("Designated Medical Event: one case warrants evaluation")
    if scenario.get("narrative"):
        h = hys_law(scenario["narrative"])
        if h["biochemical_criteria_met"]:
            out["hys_law"] = h
            if h["potential_hys_law_case"]:
                reasons_now.append("Potential Hy's law case (ALT > 3x ULN, bilirubin > 2x ULN, "
                                   "other causes documented as excluded)")
    if scenario.get("expected_per_label"):
        out["label_note"] = scenario["expected_per_label"]

    if reasons_now:
        decision = "EVALUATE NOW"
    elif reasons_monitor:
        decision = "MONITOR - review again at next case"
    else:
        decision = "ROUTINE"
    out["triage"] = {"decision": decision, "reasons": reasons_now + reasons_monitor,
                     "note": "Triage suggestion for a safety physician, not a signal decision."}
    return out


# Demo scenarios: fictional drugs, illustrative backgrounds, one real FAERS-derived class prior.
FAERS_TOTAL_REPORTS = 21054159  # openFDA snapshot used in evaluate_pv_slm.py

SCENARIOS: List[Dict[str, Any]] = [
    {
        "name": "A. One case of acute hepatic failure in a Phase 2 programme",
        "drug": "PVX-101", "event": "Acute hepatic failure", "observed": 1,
        "exposure_py": 1250, "background_per_100k_py": 1.0,
        "narrative_case": "NOV-001",
    },
    {
        "name": "B. Two intracerebral haemorrhages on an anticoagulant vs control arm",
        "drug": "PVX-101", "event": "Cerebral haemorrhage", "observed": 2,
        "exposure_py": 1250, "background_per_100k_py": 300.0,
        "comparator": {"name": "apixaban arm", "cases": 0, "exposure_py": 1250},
    },
    {
        "name": "C. Two spontaneous Stevens-Johnson syndrome reports soon after launch",
        "drug": "PVX-202", "event": "Stevens-Johnson syndrome", "observed": 2,
        "faers": {"n_drug": 150, "n_event": 30000, "n_total": FAERS_TOTAL_REPORTS},
        "exposure_py": 4000, "background_per_100k_py": 0.5,
    },
    {
        "name": "D. Two nausea reports for a new GLP-1 agonist (known class effect)",
        "drug": "PVX-202", "event": "Nausea", "observed": 2,
        "faers": {"n_drug": 150, "n_event": 792262, "n_total": FAERS_TOTAL_REPORTS},
        "exposure_py": 4000, "background_per_100k_py": 50.0,
        "class_prior": {"mean_rr": 3.8, "weight": 2.0,
                        "source": "semaglutide-nausea PRR 3.8 from the openFDA snapshot in evaluate_pv_slm.py"},
        "expected_per_label": "Nausea is listed in the PVX-202 reference safety information",
    },
]


def run(structured_cases: Optional[List[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
    by_id = {c["case_id"]: c for c in (structured_cases or [])}
    results = []
    for s in SCENARIOS:
        s = dict(s)
        if s.get("narrative_case") in by_id:
            s["narrative"] = by_id[s["narrative_case"]]["narrative"]
        results.append(assess(s))
    return results


if __name__ == "__main__":
    import json
    from novel_drug_cases import STRUCTURED_CASES
    print(json.dumps(run(STRUCTURED_CASES), indent=2))
