# VAERS spontaneous-report test: protocol

Written and hashed before pvslm was run on any VAERS report. The SHA-256 of this file is recorded in
`benchmark/vaers.json`, so any later edit is visible.

## Why

The PubMed test uses published case reports, which are cleaner than what a safety team receives.
VAERS reports are spontaneous: written by patients, clinicians and manufacturers, often short, misspelt
or copied from call notes. Every report comes with MedDRA terms coded by VAERS staff, not by us.

## Data

- Source: VAERS 2023 data set (`2023VAERSData.zip` from vaers.hhs.gov, files dated 2026-11-30): VAERSDATA,
  VAERSSYMPTOMS and VAERSVAX. US government data, public domain. The raw files are not redistributed;
  `benchmark/vaers_testset.json` lists only VAERS IDs and labels.
- Shift from training: vaccines only. pvslm was trained on drug case reports (2012-2020). Nothing in
  VAERS was seen in training or tuning.

## Sample (seed 2026)

Eligible: reports in VAERSDATA 2023 with at least 50 characters of SYMPTOM_TEXT and at least one coded term.

- **Not a reaction (negative):** "No adverse event" is coded, and every other coded term is a product or
  administration issue, i.e. matches
  `product|administ|dose|medication error|vaccination error|schedule|exposure|off label|syringe|device|immunisation|interchange|incomplete course|wrong patient|expir|storage|temperature|formulation|dispensing|circumstance|transcription`
  (case-insensitive).
- **Reaction (positive):** "No adverse event" is not coded, and at least one coded term matches neither
  that pattern nor `\btest\b` (lab-test-only terms such as "SARS-CoV-2 test positive").
- Reports that are neither are excluded.
- Draw 500 positives and 250 negatives with `random.Random(2026).sample` over VAERS IDs sorted ascending.

## Engine

`OpenEngine()` exactly as shipped (default open-licence stack, closing threshold 0.01, conformal alpha 0.05,
filters on). Input: `process("", SYMPTOM_TEXT)`. No threshold, rule or dictionary is changed for this test.
Seriousness uses `RuleBasedBaseline.seriousness(text.lower(), None)` as shipped.

## Measures (all reported, whatever they show)

1. **Detection:** AUROC of `p_ade` (positive vs negative); precision, recall and F1 at 0.5.
2. **Reaction reports wrongly closed:** positives with outcome `not_ade`. Also: share of negatives closed,
   and share of all reports routed to a human.
3. **Suspect product found:** share of positives where at least one `suspect_drugs` entry sits in the MeSH
   Vaccines branch (tree D20.215.894). Secondary: same over `all_drugs`.
4. **Event coding:** a gold MedDRA term counts as mappable if its name, or its name with British spellings
   "oe" and "ae" replaced by "e", exactly matches a MeSH term in the event branch. Over positives with at
   least one mappable term: share where any coded event equals a mapped gold heading. The share of
   positives with a mappable term is reported too.
5. **Seriousness:** gold serious = any of DIED, L_THREAT, HOSPITAL, X_STAY, DISABLE, BIRTH_DEFECT is "Y".
   Over positives: sensitivity and specificity of the rule module (any criterion fired).
6. **Subgroups:** detection, wrongly closed and event coding split by COVID-19 vs other vaccines, and by
   manufacturer reports (SPLTTYPE present) vs direct reports.

Every wrongly closed reaction report is listed by VAERS ID with its coded terms.
