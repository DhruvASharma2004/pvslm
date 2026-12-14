# v3: per-source closing thresholds and vaccine names, tested on VAERS 2025: protocol

Written and committed before v3 is built or run on any test report. The v2 classifier is not retrained; only
the closing threshold and the drug dictionary change.

## Change 1: a closing threshold per report source

`OpenEngine.process(title, text, source=...)`, with `source` one of `"literature"` (published case reports),
`"spontaneous"` (patient, clinician or manufacturer reports) or `None`.

- Each threshold uses the v2 rule on that source's part of the stored calibration set
  (`doc_open_v2/calibration.json`: the first 252 scores are PMC case reports, the remaining 400 VAERS 2023):
  the largest of 0.5, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001 that closes no reaction report;
  0.001 if none qualifies.
- Computed before writing this protocol: literature 0.001 (one calibration reaction scores 0.00087),
  spontaneous 0.1 (lowest calibration reaction 0.105; closes 199 of 200 calibration non-events).
- `source=None` uses the stricter of the two (0.001), so callers who don't say get v2 behaviour.
- The literature trade-off is published, not chosen for the user: on the 252 calibration case reports,
  threshold 0.01 would close 4 of 131 reactions and 106 of 121 non-reactions; 0.001 closes 1 and 19.
  `OpenEngine(literature_close_p=...)` lets a user pick another point. Default stays 0.001.

## Change 2: vaccine names

`vaccine_aliases.json`, built by `build_vaccine_aliases.py` from the **2023** VAERSVAX table only:

- Each `VAX_TYPE` maps to one MeSH heading: COVID19* to COVID-19 Vaccines (D000086663); VARZOS to Herpes Zoster
  Vaccine (D053061); FLU* to Influenza Vaccines (D007252); RSV to Respiratory Syncytial Virus Vaccines (D022261);
  HPV* to Papillomavirus Vaccines (D053918); TDAP, DTAP and DTAP combinations to Diphtheria-Tetanus-acellular
  Pertussis Vaccines (D022681); TD to Diphtheria-Tetanus Vaccine (D022422); HEPA and HEPAB to Hepatitis A
  Vaccines (D022362); HEP to Hepatitis B Vaccines (D017325); VARCEL to Chickenpox Vaccine (D019433); MNQ, MENB,
  MEN to Meningococcal Vaccines (D022401); MMR and MMRV to Measles-Mumps-Rubella Vaccine (D022542); PNC* and PPV
  to Pneumococcal Vaccines (D022242); HIBV to Haemophilus Vaccines (D018073); RV* to Rotavirus Vaccines
  (D022243); IPV to Poliovirus Vaccine, Inactivated (D011054); SMALLMNK to Smallpox Vaccine (D012900); RAB to
  Rabies Vaccines (D011819); TYP to Typhoid-Paratyphoid Vaccines (D014436); YF to Yellow Fever Vaccine
  (D022341); ANTH to Anthrax Vaccines (D022122). Other types are skipped.
- Aliases: every brand in parentheses in `VAX_NAME` for those types (the innermost bracket), except NO BRAND
  NAME, UNKNOWN, OTHER and FOREIGN, at least 4 characters, and not already a MeSH term. Brands seen for more
  than one heading are dropped.
- Plus this fixed list: "moderna", "pfizer-biontech", "biontech" (COVID-19 Vaccines); "covid vaccine",
  "covid shot", "covid booster", "covid-19 vaccine", "covid-19 booster" (COVID-19 Vaccines); "flu shot",
  "flu vaccine" (Influenza Vaccines); "shingles shot", "shingles vaccine" (Herpes Zoster Vaccine);
  "rsv shot", "rsv vaccine" (Respiratory Syncytial Virus Vaccines); "tetanus shot" (Diphtheria-Tetanus Vaccine);
  "pneumonia shot", "pneumonia vaccine" (Pneumococcal Vaccines). "Pfizer" alone is not added (it makes several
  vaccines and drugs).

## Tests

1. **VAERS 2025** (primary, never seen): 500 reaction + 250 non-reaction reports, labelled and sampled as in
   `vaers_protocol.md`, seed 2029. Run v2 as shipped (`OpenEngine()`, `process("", text)`) and v3
   (`process("", text, source="spontaneous")`, aliases on). Same measures as before.
2. **PubMed open test** (210 reports): v3 with `source="literature"`.
3. **VAERS 2024** (secondary: not used for any v3 choice, but already used to accept v2): v3 as in test 1.

## When v3 becomes the default

All of these, otherwise v2 stays default and the results are still published:

- VAERS 2025: v3 wrongly closes at most 10 of 500 reactions.
- VAERS 2025: v3 finds the suspect vaccine in at least 10 percentage points more reactions than v2.
- PubMed: v3 F1 at least 0.90 and at most 2 of 109 reactions wrongly closed.
