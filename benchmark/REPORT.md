# Benchmark report

Every number below is reproduced by the scripts in this repository. Raw outputs: `trained_models.json`, `feedback_modules.json`, `baseline_and_faers.json`.

## 1. Trained models (ADE-Corpus-V2)

Base model: BiomedBERT (`microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract`), fine-tuned on CPU. The corpus was de-duplicated to 20,896 unique sentences and split by a hash of the sentence text into train 70% / calibration 10% / test 20%, so no test sentence appears in training. Seed 13.

| Test set | Precision | Recall | F1 | AUROC |
|---|---|---|---|---|
| ADE sentence detection, model (4,183 sentences, 844 positive) | 0.857 | 0.929 | 0.891 | 0.987 |
| ADE sentence detection, keyword baseline | 0.48 | 0.028 | 0.054 | – |
| Drug + effect extraction (844 sentences, strict entity match) | 0.857 | 0.917 | 0.886 | – |
| – drug only | 0.942 | 0.975 | 0.958 | – |
| – effect only | 0.785 | 0.865 | 0.823 | – |

**Split-conformal routing**, calibrated on the calibration split only:

| Target coverage | Test coverage | Routed to human | Accuracy on the rest |
|---|---|---|---|
| 95% | 96.3% | 1.7% | 96.3% |
| 90% | 95.4% | 7.3% | 97.9% |

**Failure found on synthetic case narratives.** The extractor found the correct event wording in all 3 held-out cases the keyword baseline could not code. The sentence classifier transferred poorly: in several multi-sentence narratives no single sentence scored as an adverse event, because the training sentences state drug and effect together while clinical narratives spread them across sentences.

## 2. Rule baseline (9 synthetic cases)

Six *dev* cases were used to write the rules; three *held-out* cases were not.

| Measure | Dev (6) | Held-out (3) |
|---|---|---|
| MedDRA term correct | 6/6 | 0/3 |
| Seriousness correct | 6/6 | 3/3 |
| Naranjo category correct | 6/6 | 0/3 |
| WHO-UMC category correct | 6/6 | 2/3 |
| Evidence quoted verbatim | 6/6 | 3/3 |

Held-out MedDRA: all 3 left uncoded and routed to a human, none mis-coded.

**Correction.** An earlier version reported 1/3 held-out Naranjo. Two phrases copied from held-out narratives had leaked into the rules; they were removed and the honest result is 0/3.

## 3. Causality module

| Measure | Dev (6) | Held-out (3) |
|---|---|---|
| Naranjo category matches reference | 6/6 | 1/3 |
| Reference score inside reported range | 6/6 | 3/3 |
| WHO-UMC matches reference | 6/6 | 1/3 |

Where a narrative never states when the event began relative to the drug, the module returns WHO-UMC Conditional/Unclassified rather than guessing; this lowers the held-out WHO-UMC match.

## 4. Signals from one or two cases

| Scenario | Standard method flags | Triage |
|---|---|---|
| A. One case of acute hepatic failure in a Phase 2 programme | no database counts | EVALUATE NOW |
| B. Two intracerebral haemorrhages on an anticoagulant vs control arm | no database counts | MONITOR - review again at next case |
| C. Two spontaneous Stevens-Johnson syndrome reports soon after launch | False | EVALUATE NOW |
| D. Two nausea reports for a new GLP-1 agonist (known class effect) | False | ROUTINE |

Background rates are illustrative placeholders, not sourced epidemiology.

## 5. Quality control

Planted errors in 6 structured cases (QC date 2026-11-27):

| Case | Planted | Checks that fired |
|---|---|---|
| NOV-003 | duplicate of NOV-002 | dates, duplicate |
| NOV-004 | fatal outcome coded non-serious; event onset before drug start | dates, seriousness |
| NOV-005 | no identifiable patient or reporter - not a valid ICSR | validity |
| NOV-006 | expedited report overdue at the QC date (2026-11-27) | reporting clock |

NOV-001 and NOV-002 are the clean controls. Error flags on them: 0 (NOV-001 gets a correct 7-day deadline reminder, which is not counted as an error). An edited record was detected by the SHA-256 check. The same person wrote the checks and the test cases, so this shows the checks work as designed, not real-world performance.

## 6. FAERS positive controls

| Drug / event | Reports | PRR | IC025 | Flagged |
|---|---|---|---|---|
| Fam-trastuzumab deruxtecan / Interstitial lung disease | 1,100 | 44.79 | 5.33 | True |
| Axicabtagene ciloleucel / Immune effector cell-associated neurotoxicity syndrome | 2,149 | 1177.55 | 9.25 | True |
| Atorvastatin calcium / Rhabdomyolysis | 2,255 | 4.78 | 2.12 | True |
| Dupilumab / Conjunctivitis | 6,096 | 19.36 | 3.69 | True |
| Semaglutide / Nausea | 11,150 | 3.84 | 1.89 | True |

Known label warnings used to check the statistics, not new signals. Counts are reports, not patients.

## 7. Real-world test: published case reports (PubMed, 2021–2024)

**Data.** 300 PubMed case reports published 2021–2024. 150 are indexed by NLM with a drug in the Chemicals and Drugs branch tagged *adverse effects* plus an event tagged *chemically induced* (drug-reaction reports); 150 are case reports with no adverse-effect, chemically-induced, poisoning or toxicity indexing. Labels come from NLM's MeSH indexers, not from the author. A fixed random 30% (90 reports) was used to choose the closing rule; the other 210 (109 reaction reports) were scored once. 0 abstract sentences appear in the ADE-Corpus-V2 training data. Only PMIDs and MeSH labels are stored in the repository (`benchmark/pubmed_testset.json`); the copyrighted abstracts are downloaded at run time. Raw output: `realworld.json`.

| Measure (210 test reports) | Result |
|---|---|
| Reaction report detection, AUROC | 0.969 |
| Reaction report detection, precision / recall / F1 (p > 0.5) | 0.96 / 0.89 / 0.92 |
| Same, titles removed | F1 0.91 |
| Document-level logistic model on top (fitted on tune split) | F1 0.92, no gain, not used |
| Suspect drug found, matched to NLM's heading via MeSH (incl. drug class) | 86% (crude name match: 70%) |
| Event coded to the same MeSH heading NLM chose | 82% |

**Open coding.** Extracted drugs and events are mapped to MeSH 2025 (NLM, free to use) with `mesh_normalise.py`, including supplementary records for new drugs (pembrolizumab → *Antibodies, Monoclonal, Humanized*; pharmacological action *Immune Checkpoint Inhibitors*). MedDRA remains the regulatory standard and needs a licence; MeSH coding lets most reports proceed without the demo MedDRA subset.

**Outcomes per report (default rule).**

| True label | Closed as "not an ADE" | Sent to human review | Accepted automatically |
|---|---|---|---|
| Not a reaction report (101) | 90 | 7 | 4 |
| Reaction report (109) | **7** | 23 | 79 |

**Closing rule.** Missing a real reaction report is the costliest error, so the threshold for closing a report was chosen on the tune split only: the rule that closed the most non-reaction reports with zero missed reaction reports there (best sentence p < 0.05). On the test split it still missed 7 of 109 (6.4%). A stricter mode (`ModelAssistedEngine(strict=True)`, also requires that no drug was extracted) missed 3 of 109 and closed 73 of 101 non-reaction reports.

| Rule | Tune: missed / closed | Test: missed / closed |
|---|---|---|
| p < 0.5 (previous behaviour) | 5/41 · 48/49 | 12/109 · 97/101 |
| **p < 0.05 (default)** | 0/41 · 43/49 | **7/109 · 90/101** |
| strict, p < 0.05 | 0/41 · 36/49 | 3/109 · 73/101 |

**What the misses look like.** Of the 7 reports the default rule closed, two have debatable labels (one patient was explicitly "gadolinium-naïve"; one report is about surgery for dystonia). The rest are real misses where the narrative names a drug class or procedure rather than a drug (local anaesthetic spread, antiretroviral-associated ptosis, steroid-related haematoma, TNF inhibitor and malignancy). Drug extraction also misses abbreviations (ICIs, ICS) and COVID-19 vaccines, which post-date the training corpus. On the synthetic cases, SYN-003 (intracerebral haemorrhage on an anticoagulant) is now closed by the default rule; strict mode keeps it.

**Caveat.** Published case reports are written to describe a reaction, so they are easier than spontaneous reports or company case narratives. This is the first test on real text, not a validation.

## 8. Open-licence stack (default from this version)

ADE-Corpus-V2 has an unknown licence, so the models in sections 1 and 7 are research demos only. The open stack replaces every component that depended on it:

| Component | Before | Open stack |
|---|---|---|
| Report classifier | BiomedBERT on ADE-Corpus-V2 sentences | BiomedBERT (MIT) fine-tuned on 1,427 PubMed Central case reports, 2012–2020, **CC BY or CC0 only** |
| Drug and event extraction | BiomedBERT tagger on ADE-Corpus-V2 | MeSH 2025 dictionary matching (NLM, free to use), no training data |
| Negation | none | events after "no / without / denied / ruled out …" dropped |

**Training data.** `open_data.py` keeps an article only if PMC lists its licence as CC BY (any version) or CC0, so commercial use is allowed with attribution. Of 4,628 candidate open-access case reports checked, 1,882 qualified; 1,679 were kept after label filtering (865 reaction reports; licences: CC BY 4.0 1,215, CC BY 3.0 307, CC BY 2.0 122, CC BY 2.5 31, other CC BY 2, CC0 2). Labels use the same MeSH definition as the real-world test. Split: 1,427 train, 252 calibration. Training: 2 epochs, 256 tokens, effective batch 16, 30 minutes on 2 CPU cores. Every source article is listed with its licence URL in `open_training_sources.json`.

**Same real-world test as section 7** (210 PubMed case reports 2021–2024; training ends 2020, so no overlap). The closing threshold was again chosen on the 90-report tune split with the same rule (most closures, zero missed reaction reports there): p < 0.01.

| Measure (210 test reports) | ADE-Corpus models (§7) | **Open stack** |
|---|---|---|
| Reaction report detection, AUROC | 0.969 | **0.986** |
| Precision / recall / F1 | 0.96 / 0.89 / 0.92 | **0.955 / 0.972 / 0.964** |
| Real reaction reports closed as "not an ADE" | 7 / 109 | **0 / 109** |
| Suspect drug found (MeSH-matched) | 86% (all extracted drugs) | **90%** (1.5 suspect drugs flagged per report) |
| Event coded to NLM's exact heading | **82%** | 79% |
| Reports sent to a human | 14% | 17% |

| True label | Closed | Human review | Accepted |
|---|---|---|---|
| Not a reaction report (101) | 85 | 13 | 3 |
| Reaction report (109) | 0 | 22 | 87 |

**Tried and rejected.** Filtering events that read as the indication or history ("patient with …", "treated for …") and keeping only drugs with a MeSH pharmacological action lowered tune-split suspect-drug recall from 0.93 to 0.78 and event coding from 0.81 to 0.78, so they were dropped before the test split was scored. Negation filtering left tune and test results unchanged and fixes cases such as "swelling *without urticaria*".

**Caveats.** Training and test data are both case reports labelled by the same MeSH rule, so the open classifier is tested in-distribution; the sentence-level ADE-Corpus model was not. On the synthetic narratives (no title, different style) every case is flagged as a reaction, including SYN-003, but all go to human review because the conformal check is unsure, and the dictionary often picks the indication (type 2 diabetes, hyperlipidaemia) rather than the reaction as the event. The model weights (≈440 MB) are not committed; `python3 train_open_model.py` rebuilds them.

## 9. Spontaneous reports (VAERS 2023): failed

Protocol written and committed before any run ([`vaers_protocol.md`](vaers_protocol.md), SHA-256 `ae387a30…0ebf8`, recorded in `vaers.json`). Script: `evaluate_vaers.py`. Sample (seed 2026): 500 reaction reports and 250 reports coded "No adverse event" with only product or administration issues, drawn from 59,438 and 13,354 eligible. Engine run as shipped, nothing tuned. Two full runs gave identical results.

| Measure | All | COVID-19 | Other vaccines | Manufacturer | Direct |
|---|---|---|---|---|---|
| Reports (reaction / not) | 500 / 250 | 339 / 132 | 161 / 118 | 199 / 162 | 301 / 88 |
| AUROC | 0.203 | 0.156 | 0.310 | 0.313 | 0.183 |
| F1 at 0.5 | 0.264 | 0.182 | 0.384 | 0.396 | 0.087 |
| Reactions wrongly closed | 105 | 81 | 24 | 16 | 89 |
| Event coding hit | 0.199 | 0.169 | 0.269 | 0.281 | 0.147 |

| Outcome | Closed | Review | Accepted |
|---|---|---|---|
| Not a reaction (250) | 2 | 238 | 10 |
| Reaction (500) | 105 | 368 | 27 |

- Suspect vaccine found (MeSH Vaccines branch): 37.0% of reactions; any vaccine mentioned anywhere: 44.6%.
- Event coding: 443 of 500 reactions (88.6%) had a VAERS term that maps to MeSH by name; 19.9% of those got a matching code.
- Seriousness rules: 150 serious reactions; sensitivity 0.293, specificity 0.986.
- Every wrongly closed report is listed by VAERS ID in `vaers.json`; per-report scores are in `vaers_rows.json` (IDs and scores only, no text).

**Post hoc, not in the protocol.** Median report score: not a reaction, manufacturer-written 0.913; not a reaction, direct 0.194; reaction, manufacturer-written 0.294; reaction, direct 0.019. The classifier scores formal case-report phrasing, not whether a reaction occurred. Wrongly closed reports include an injection-site reaction 4 inches across and a child who went limp and pale right after vaccination.

**Conclusion.** The open stack should not be used on spontaneous reports. The PubMed results stand for published case reports only. A fix needs spontaneous-report training text (for example, VAERS narratives with their coded terms), followed by a fresh pre-registered test on a different year.


## 10. Retraining on spontaneous reports (v2): passed, now the default

Protocol and pass criteria committed before training: [`spontaneous_v2_protocol.md`](spontaneous_v2_protocol.md). Code: `train_spontaneous.py`, `seriousness_v2.py`, `OpenEngine.v2`. v2 passed every pre-registered rule and is now the default `OpenEngine()`; the earlier model is `OpenEngine.v1()`.

- **Training:** the 1,427 open PMC case reports plus 1,600 VAERS 2023 reports (400 each: reaction or not, written by a manufacturer or directly), none from the 750 test IDs (`vaers_train_v2.json`). 55.7 minutes on 2 CPU cores.
- **Closing threshold:** no candidate closed zero reactions in the 652-report calibration set (one reaction scored 0.00087), so the protocol's fallback of 0.001 applies (`doc_open_v2/calibration.json`).

| Test | Model | AUROC | F1 | Reactions wrongly closed | Non-reactions closed | Sent to a human |
|---|---|---|---|---|---|---|
| VAERS 2023, same 750 held-out reports | v1 | 0.203 | 0.264 | 105 / 500 | 2 / 250 | 80.8% |
| | **v2** | **0.999** | **0.996** | **1 / 500** | 237 / 250 | 45.3% |
| PubMed open test, 210 reports | v1 | 0.986 | 0.964 | 0 / 109 | 85 / 101 | see §8 |
| | **v2** | 0.989 | 0.940 | 0 / 109 | **0 / 101** | 64.3% |

- On VAERS 2023, v2 finds the suspect vaccine in 38.2% of reactions (v1: 37.0%) and codes a matching event in 51.5% (v1: 19.9%).
- Seriousness v2 (developed on 2023 reports outside the test set): sensitivity 0.520, specificity 0.980 on the 150 serious test reactions (v1: 0.293, 0.986).
- **Cost:** with the 0.001 threshold, v2 closes none of the 101 PubMed non-reaction reports (v1 closed 85), so more reports go to a human.
- **Post hoc check, not in the protocol:** 209 of the 250 VAERS non-event reports say in their text that there was no adverse event. Against the 41 that don't, v2's AUROC is 0.998 (v1: 0.236), so v2 is not just matching that phrase. But VAERS non-events are a narrow kind of report (product and dosing errors), so this measures separating reactions from those, not from every kind of non-event.
- Same-year results are optimistic. The protocol's pass test is VAERS 2024, which no part of v2 has seen.

### VAERS 2024: the pass test

750 reports sampled exactly as in `vaers_protocol.md` with seed 2028, from 31,506 reaction and 6,940 non-reaction reports received in 2024 (`vaers_testset_2024.json`; no overlap with any v2 training or calibration report). Results: `vaers_2024.json` (v1 and v2), per-report scores in `vaers_2024_v1_rows.json` and `vaers_2024_v2_rows.json`.

| Measure | v1 | v2 | Rule |
|---|---|---|---|
| AUROC | 0.257 | **0.995** | ≥ 0.85: pass |
| F1 at 0.5 | 0.326 | 0.988 | |
| Reactions wrongly closed | 90 / 500 | **3 / 500** | ≤ 10: pass |
| Non-reactions closed | 2 / 250 | 234 / 250 | |
| Sent to a human | 82.3% | 38.9% | |
| Suspect vaccine found | 52.0% | 55.2% | |
| Event coding hit (406 with a mappable term) | 0.300 | 0.549 | |
| Seriousness v1 rules (56 serious) | 0.339 sens, 0.993 spec | same | |
| Seriousness v2 rules | 0.607 sens, 0.984 spec | same | |

PubMed rule (F1 ≥ 0.90, ≤ 2 of 109 closed): v2 F1 0.940, 0 of 109 closed: pass (`realworld_open_v2.json`).

v2 by subgroup (AUROC; reactions wrongly closed): COVID-19 0.996, 1/227; other vaccines 0.995, 2/273; manufacturer reports 0.998, 0/164; direct reports 0.995, 3/336.

The three closed reactions (VAERS 2785650, 2785284, 2797056) are borderline: a reaction described as happening in 2007, fatigue after an extra dose, and injection-site pain with no other effect reported.

Post hoc, not in the protocol: against the 64 non-events whose text doesn't say there was no adverse event, AUROC is 0.992 for v2 (v1: 0.299).

**Checks:** the default `OpenEngine()` loads v2 with its stored calibration scores and gives outputs identical to the tested `OpenEngine.v2(...)` on 30 of 30 sampled 2024 reports; `OpenEngine.v1()` reproduces `realworld_open.json` and `vaers.json` byte for byte.

## 11. v3.1: vaccine names and the product field: passed, now the default

Protocol and amendment: [`v3_protocol.md`](v3_protocol.md), both committed before the 2025 data was downloaded. The classifier is v2's; only the dictionary and the input change.

**Development (VAERS 2024 and PubMed).** v3 as first specified (spontaneous threshold 0.1, vaccine names) wrongly closed 9 of 500 2024 reactions against v2's 3 and closed 249 against 234 of 250 non-events (`vaers_2024_v3.json`). Vaccine names alone raised suspect-vaccine recall from 55.2% to 57.4%, because most narratives never name the vaccine. The amendment kept the 0.001 threshold, kept the names (54, from the 2023 vaccine table: `vaccine_aliases.json`), and added the structured product field. On 2023 VAERSVAX names the matcher codes 95.3% of entries as vaccines; the misses are names like "ZOSTER (NO BRAND NAME)". PubMed with the literature threshold is identical to v2 (`realworld_open_v3.json`: F1 0.940, 0 of 109 closed).

**Case-report threshold.** On the 252 calibration case reports: 0.01 closes 4 of 131 reactions and 106 of 121 non-reactions; 0.001 closes 1 and 19. The lowest-scoring "reactions" are weak labels (e.g. a lung tumour report tagged for a passing mention of chemotherapy anaemia). The default stays 0.001; `literature_close_p` lets a user choose.

**VAERS 2025 (the pass test).** 500 + 250 reports, seed 2029, from 25,553 and 5,006 eligible; none overlaps any report used before (`vaers_testset_2025.json`). Since May 2025 VAERS also publishes secondary reports of already-reported events; no two sampled reports share age, sex, state, vaccination date and vaccines.

| Measure | v2 | v3.1 | Rule |
|---|---|---|---|
| Reactions wrongly closed | 1 / 500 | 1 / 500 | ≤ 10 and ≤ v2 + 2: pass |
| Suspect vaccine, text only | 47.4% | 53.6% | ≥ v2: pass |
| Suspect vaccine, with product field | n/a | 97.8% | ≥ 90%: pass |
| AUROC / F1 | 0.999 / 0.990 | 0.999 / 0.990 | |
| Non-reactions closed | 233 / 250 | 233 / 250 | |
| Sent to a human | 42.1% | 27.7% | |
| Event coding hit | 0.593 | 0.586 | |
| Seriousness v2 rules (58 serious) | 0.431 sens, 0.984 spec | same | |

Reactions accepted automatically rise from 200 to 308 because more reports now carry a coded suspect product; the closed reaction is the same in both (VAERS 2854717: extra dose, injection-site bruising and discomfort). Results: `vaers_2025_v3test.json`, `vaers_2025_v2.json`, `vaers_2025_v31.json`, per-report rows alongside.

**Checks.** The default `OpenEngine()` matches the tested v3.1 on 30 of 30 sampled 2025 reports; `OpenEngine(vaccine_aliases=False)` matches v2 on the same 30; `OpenEngine.v1()` reproduces `realworld_open.json`.

