# pvslm

Reads adverse event reports the way a drug-safety scientist does, and hands the case to a human when it is unsure.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25262223.svg)](https://doi.org/10.5281/zenodo.25262223) This DOI covers all versions. v3.1.0, the version tested in the preprint, has its own: [10.5281/zenodo.25262224](https://doi.org/10.5281/zenodo.25262224).

The evaluation is described in Sharma, D. A. (2026), *Writing style as a shortcut in adverse-event report triage: pre-registered evaluation on spontaneous vaccine reports from three years*, preprint, [doi:10.5281/zenodo.25339179](https://doi.org/10.5281/zenodo.25339179).

Pharmacovigilance teams turn free-text reports into coded, assessed cases: what happened, to whom, on which drug, how serious, and whether the drug caused it. `pvslm` does that triage with two small trained models and a transparent rule layer. It also handles three things standard tools are weak at: signals from only one or two cases, causality when information is missing, and quality control.

**Default: the open-licence stack, v3.1.** The report classifier is trained on CC BY / CC0 case reports plus public-domain VAERS spontaneous reports, and drug and event names come from MeSH, NLM's free vocabulary, so no component depends on data with an unknown licence. v3.1 adds vaccine brand names and reads a report's structured product field. `OpenEngine(vaccine_aliases=False)` is v2; the earlier case-report-only model (`OpenEngine.v1()`) and the ADE-Corpus-V2 models are kept for comparison.

**Status: research prototype.** Worked examples are synthetic (PVX-101 and PVX-202 are fictional compounds); the real-world test uses published PubMed case reports. Nothing here is validated for regulated (GxP) use.

**Spontaneous reports: v1 failed, v2 passed a pre-registered test.** The first open model scored below chance on VAERS reports (AUROC 0.20): it learned the writing style of published case reports, not what a reaction is. v2 was retrained with VAERS 2023 reports and then tested on 750 VAERS 2024 reports it had never seen: AUROC 0.995, 3 of 500 real reactions wrongly closed. v3.1 then passed a third pre-registered test on 750 VAERS 2025 reports: 1 of 500 reactions wrongly closed, suspect vaccine found in 98% when the report's product field is passed. All results, and the rules fixed before each run, are below.

## Benchmark

Scored on held-out data that no model or rule saw during development. Full method, every score and every failure: [`benchmark/REPORT.md`](benchmark/REPORT.md).

| Task | Result |
|---|---|
| Adverse-event sentence detection (4,183 unseen sentences) | **F1 0.89**, AUROC 0.99. Keyword baseline: F1 0.05 |
| Drug and effect extraction (844 unseen sentences, strict match) | **F1 0.89** (drug 0.96, effect 0.82) |
| Routing uncertain cases to a human (split conformal) | 96% coverage with 2–7% of sentences routed |
| Known FDA label warnings recovered from FAERS | 5 of 5 flagged (BCPNN IC025 > 0) |
| QC on cases with planted errors | 5 of 5 caught, 0 false alarms |

**Real-world test** on 210 published PubMed case reports (2021–2024), labelled by NLM indexers, none seen in training:

| Task | Result |
|---|---|
| Spotting drug-reaction reports | **F1 0.92**, AUROC 0.97 |
| Suspect drug found (MeSH-normalised) | 86% |
| Event coded to the same MeSH heading as NLM | 82% |
| Real reaction reports wrongly closed | 7 of 109 by default; 3 of 109 in strict mode |

**Open-licence stack**, same 210 reports:

| Task | v1 | v2 (default) |
|---|---|---|
| Spotting drug-reaction reports | **F1 0.96**, AUROC 0.99 | **F1 0.94**, AUROC 0.99 |
| Real reaction reports wrongly closed | **0 of 109** | **0 of 109** |
| Non-reaction reports closed (less human work) | 85 of 101 | 0 of 101 |
| Suspect drug found | 90% | 87% |
| Event coded to the same MeSH heading as NLM | 79% | 80% |

v2's trade-off: its calibrated closing threshold (0.001) is stricter, so on published case reports it sends every non-reaction report to a human instead of closing it.

**Spontaneous reports, v3.1 (VAERS 2025, never seen).** Same sampling, seed 2029; rules committed before the 2025 data was downloaded: [`benchmark/v3_protocol.md`](benchmark/v3_protocol.md), including an amendment made after development runs on 2024.

| Task | v2 | v3.1 (default) | Pass rule |
|---|---|---|---|
| Real reaction reports wrongly closed | 1 of 500 | **1 of 500** | ≤ 10, and ≤ v2 + 2 |
| Suspect vaccine found, from text alone | 47% | 54% | ≥ v2 |
| Suspect vaccine found, with the report's product field | n/a | **98%** | ≥ 90% |
| Spotting reaction reports | AUROC 0.999 | AUROC 0.999 | |
| Non-reaction reports closed | 233 of 250 | 233 of 250 | |
| Reports sent to a human | 42% | 28% | |
| Event coded to a matching VAERS term | 59% | 59% | |
| Serious cases caught (rule module v2) | 43% | 43% | |

The one closed reaction (VAERS 2854717) is an extra dose with injection-site bruising and discomfort. Dropped during development: a looser closing threshold for spontaneous reports (0.1). On 2024 it closed 15 more non-events but missed 6 more reactions, so the default stays 0.001 (`spontaneous_close_p` keeps it available).

**Spontaneous reports (VAERS 2024, never seen by either model).** 500 reactions and 250 reports with no adverse event, terms coded by VAERS staff. Pass rules committed before v2 was trained: [`benchmark/spontaneous_v2_protocol.md`](benchmark/spontaneous_v2_protocol.md).

| Task | v1 | v2 (default) | Pass rule |
|---|---|---|---|
| Spotting reaction reports | AUROC 0.26, F1 0.33 | **AUROC 0.995**, F1 0.99 | AUROC ≥ 0.85 |
| Real reaction reports wrongly closed | 90 of 500 | **3 of 500** | ≤ 10 |
| Non-reaction reports closed | 2 of 250 | 234 of 250 | |
| Reports sent to a human | 82% | 39% | |
| Suspect vaccine found | 52% | 55% | |
| Event coded to a matching VAERS term | 30% | 55% | |
| Serious cases caught (rule module v1 / v2) | 34% / 61% | 34% / 61% | |

The three reactions v2 closed are borderline: a reaction described as happening in 2007, fatigue after an extra dose, and injection-site pain with nothing else reported. Caveat: VAERS non-events are mostly dosing and storage errors, so this tests separating reactions from those, not from every kind of non-event. Against the 64 non-events whose text doesn't say "no adverse event", v2's AUROC is 0.992 (post hoc).

**Earlier spontaneous-report test: v1 failed.** 750 VAERS 2023 reports (500 reactions, 250 with no adverse event). Protocol committed before the run: [`benchmark/vaers_protocol.md`](benchmark/vaers_protocol.md).

| Task | Result |
|---|---|
| Spotting reaction reports | **AUROC 0.20** (below chance), F1 0.26 |
| Real reaction reports wrongly closed | **105 of 500** (89 of 301 written directly by patients or clinicians) |
| Reports sent to a human | 81% |
| Suspect vaccine found | 37% |
| Event coded to a matching VAERS term | 20% |
| Serious cases caught by the rule module | 29% (specificity 99%) |

Why: manufacturer-written reports of product errors with no adverse event scored a median 0.91; reactions in a patient's or clinician's own words scored 0.02. The classifier rewarded formal case-report phrasing. v2 fixed this with spontaneous-report training text, balanced so that who wrote a report can't stand in for the label. On these same 750 reports (held out from training) v2 scores AUROC 0.999 and closes 1 of 500 reactions.

## What it does

1. **Reads the report.** A fine-tuned BiomedBERT model finds the sentences that describe an adverse drug event; a second extracts the drug and the effect.
2. **Triage.** Seriousness (ICH E2A), label expectedness, and open coding of drug and event to MeSH (NLM's free vocabulary), plus a MedDRA demo subset. Each report ends as *not an ADE*, *human review* or *accepted*; terms that match nothing are routed to a coder, never guessed.
3. **Causality.** All ten Naranjo questions answered yes / no / unknown with the sentence behind each answer, the range the score could reach once unknowns are filled, WHO-UMC criteria, and the follow-up questions worth asking the reporter.
4. **Signals from one or two cases.** Observed vs expected with an exact Poisson test, a Bayesian estimate that can borrow from the drug class, and single-case rules (designated medical events, Hy's law), alongside standard PRR / ROR / BCPNN on live openFDA counts.
5. **Quality control.** Validity criteria (ICH E2D), date logic, seriousness vs narrative, coding support, duplicates, 7- and 15-day reporting clocks, and a SHA-256 check that catches edited records.

## Install

```bash
git clone https://github.com/DhruvASharma2004/pvslm.git && cd pvslm
pip install -r requirements.txt   # only needed for the trained models
```

The default classifier's weights (419 MB) are on Hugging Face at [DhruvASharma/pvslm-classifier](https://huggingface.co/DhruvASharma/pvslm-classifier). `OpenEngine()` downloads them on first use and checks their SHA-256 against the tested weights, so the benchmark below runs without retraining. To rebuild them from the source data instead, see "v2" under Use.

## Use

```bash
python3 evaluate_pv_slm.py --live      # rule baseline + live FAERS statistics (standard library)
python3 run_feedback_modules.py        # small-case signals, causality, QC (standard library)

python3 ade_data.py                    # download ADE-Corpus-V2, build leak-free splits
python3 train_ade_models.py cls        # ~18 min on 2 CPU cores
python3 train_ade_models.py ner        # ~11 min
python3 evaluate_ade_models.py         # reproduces the benchmark numbers
python3 model_engine.py                # model-assisted processing of the example cases

python3 mesh_normalise.py download     # MeSH 2025 from NLM (~150 MB), builds the local index
python3 pubmed_realworld.py fetch      # downloads the 300 test abstracts listed in benchmark/pubmed_testset.json
python3 evaluate_realworld.py          # real-world benchmark (~5 min on CPU)

# open-licence stack (default)
python3 open_data.py build             # CC BY / CC0 PMC case reports 2012-2020 (~25 min, NCBI rate limits)
python3 train_open_model.py            # ~30 min on 2 CPU cores
python3 evaluate_open.py               # real-world benchmark for the open stack

# v2 (default): download 2023VAERSData.zip and 2024VAERSData.zip from vaers.hhs.gov and unzip them
python3 train_spontaneous.py build 2023VAERSData      # training IDs, source-balanced
python3 train_spontaneous.py train 2023VAERSData      # ~56 min on 2 CPU cores -> artifacts/models/doc_open_v2/
python3 train_spontaneous.py calibrate 2023VAERSData  # closing threshold and stored calibration scores
python3 evaluate_open.py --v2 2023VAERSData           # PubMed check for v2
python3 evaluate_vaers.py run 2023VAERSData           # v1 on VAERS 2023 -> benchmark/vaers.json
python3 evaluate_vaers.py run-v2 2023VAERSData        # v2 on the same 750 held-out reports
python3 evaluate_vaers.py build-2024 2024VAERSData
python3 evaluate_vaers.py run-2024 2024VAERSData 2023VAERSData   # v1 and v2 -> benchmark/vaers_2024.json
python3 build_vaccine_aliases.py 2023VAERSData        # vaccine names for v3.1
python3 evaluate_open.py --v3                         # PubMed check for v3.1
python3 evaluate_vaers.py build-2025 2025VAERSData
python3 evaluate_vaers.py run-2025 2025VAERSData      # v2 and v3.1 -> benchmark/vaers_2025_v3test.json
```

```python
from open_engine import OpenEngine
eng = OpenEngine()
r = eng.process(title, abstract_or_narrative, products=["Shingrix"])   # products: the report's suspect-product field, if any
r["outcome"]           # "not_ade" | "ade_review" | "ade_auto"
r["suspect_drugs"], r["events"], r["evidence_sentence"], r["reasons"]
```

`train_pv_slm.py` is a QLoRA scaffold for a larger (8B) model. It has not been run and needs a GPU.

## Limits

- The ADE-Corpus models learned from published case-report sentences, which are written to describe a reaction. v2 adds VAERS spontaneous reports; company case narratives and non-vaccine spontaneous reports (e.g. MedWatch) are untested.
- The older stack's closing rule misses about 6% of real reaction reports (`strict=True` lowers this). The open stack missed none of 109, but that is one test set.
- ADE-Corpus-V2 is listed with an unknown licence, so the older sentence models are research demos only. The open stack avoids it: its training text is CC BY / CC0 (attribution list in `benchmark/open_training_sources.json`).
- v1 was trained and tested on the same kind of text and failed on spontaneous reports (AUROC 0.20 on VAERS 2023). v2 passed on VAERS 2024 and v3.1 on VAERS 2025, but VAERS covers vaccines only and its non-events are mostly product errors.
- On published case reports the default closes almost no non-reactions, to avoid missing reactions; on the 252 calibration case reports, a threshold of 0.01 would close 106 of 121 non-reactions but miss 4 of 131 reactions. `literature_close_p` sets this; the default stays safe.
- v2 closes almost no published-case-report non-reactions (0 of 101), so on that kind of text it saves less human work than v1.
- MedDRA terms here are a small demo subset. Real use needs a licensed MedDRA dictionary; MeSH is the open stand-in.
- Background incidence rates in the signal examples are illustrative placeholders.
- No component is validated for regulated use, and none replaces a qualified safety physician.

## Data and references

ADE-Corpus-V2 (Gurulingappa et al., *J Biomed Inform* 2012) · BiomedBERT (Gu et al., *ACM Trans Comput Healthc* 2021; MIT licence) · openFDA FAERS · Naranjo et al., *Clin Pharmacol Ther* 1981 · WHO-UMC causality system · ICH E2A, E2D · Norén et al., *Stat Methods Med Res* 2013 · FDA DILI guidance 2009 (Hy's law) · Angelopoulos & Bates, arXiv:2107.07511 · PubMed and MeSH 2025, courtesy of the U.S. National Library of Medicine (use does not imply NLM endorsement) · Open-stack training text: 1,679 PubMed Central open-access case reports under CC BY / CC0, listed with licences in `benchmark/open_training_sources.json`.

## License

Copyright (C) 2026 Dhruv Akhilesh Sharma. Licensed under the GNU Affero General Public License v3.0 (see `LICENSE`). For a commercial licence, email dhruva.bioin@gmail.com.
