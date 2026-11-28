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

False alarms on clean cases: 0. An edited record was detected by the SHA-256 check. The same person wrote the checks and the test cases, so this shows the checks work as designed, not real-world performance.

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
