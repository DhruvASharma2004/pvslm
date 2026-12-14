# pvslm

Reads adverse event reports the way a drug-safety scientist does, and hands the case to a human when it is unsure.

Pharmacovigilance teams turn free-text reports into coded, assessed cases: what happened, to whom, on which drug, how serious, and whether the drug caused it. `pvslm` does that triage with two small trained models and a transparent rule layer. It also handles three things standard tools are weak at: signals from only one or two cases, causality when information is missing, and quality control.

**Default: the open-licence stack.** The report classifier is trained only on CC BY / CC0 case reports and drug and event names come from MeSH, NLM's free vocabulary, so no component depends on data with an unknown licence. The older ADE-Corpus-V2 models are kept for comparison.

**Status: research prototype.** Worked examples are synthetic (PVX-101 and PVX-202 are fictional compounds); the real-world test uses published PubMed case reports. Nothing here is validated for regulated (GxP) use.

**It does not work on spontaneous reports.** On 750 VAERS reports it scored below chance (AUROC 0.20) and wrongly closed 105 of 500 real reactions: it learned the writing style of published case reports, not what a reaction is. Use it on published case reports only. Details below.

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

**Open-licence stack** (default), same 210 reports:

| Task | Result |
|---|---|
| Spotting drug-reaction reports | **F1 0.96**, AUROC 0.99 |
| Real reaction reports wrongly closed | **0 of 109** |
| Suspect drug found | 90% |
| Event coded to the same MeSH heading as NLM | 79% |

**Spontaneous-report test: failed.** 750 VAERS 2023 reports (500 reactions, 250 with no adverse event), terms coded by VAERS staff. Protocol committed before the run: [`benchmark/vaers_protocol.md`](benchmark/vaers_protocol.md).

| Task | Result |
|---|---|
| Spotting reaction reports | **AUROC 0.20** (below chance), F1 0.26 |
| Real reaction reports wrongly closed | **105 of 500** (89 of 301 written directly by patients or clinicians) |
| Reports sent to a human | 81% |
| Suspect vaccine found | 37% |
| Event coded to a matching VAERS term | 20% |
| Serious cases caught by the rule module | 29% (specificity 99%) |

Why: manufacturer-written reports of product errors with no adverse event scored a median 0.91; reactions in a patient's or clinician's own words scored 0.02. The classifier rewards formal case-report phrasing. Fixing this needs spontaneous-report training text, not a threshold change.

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

# spontaneous-report test: download 2023VAERSData.zip from vaers.hhs.gov and unzip it
python3 evaluate_vaers.py build 2023VAERSData   # sample per benchmark/vaers_protocol.md
python3 evaluate_vaers.py run 2023VAERSData     # ~10 min on CPU -> benchmark/vaers.json
```

```python
from open_engine import OpenEngine
eng = OpenEngine()
r = eng.process(title, abstract_or_narrative)
r["outcome"]           # "not_ade" | "ade_review" | "ade_auto"
r["suspect_drugs"], r["events"], r["evidence_sentence"], r["reasons"]
```

`train_pv_slm.py` is a QLoRA scaffold for a larger (8B) model. It has not been run and needs a GPU.

## Limits

- The trained models learned from published case-report sentences, not company case narratives. Published case reports are written to describe a reaction, so they are easier than spontaneous reports.
- The older stack's closing rule misses about 6% of real reaction reports (`strict=True` lowers this). The open stack missed none of 109, but that is one test set.
- ADE-Corpus-V2 is listed with an unknown licence, so the older sentence models are research demos only. The open stack avoids it: its training text is CC BY / CC0 (attribution list in `benchmark/open_training_sources.json`).
- The open classifier is trained and tested on the same kind of text (MeSH-labelled case reports), so its scores are in-distribution. On spontaneous VAERS reports it failed (AUROC 0.20, 105 of 500 reactions wrongly closed). Company narratives are untested.
- MedDRA terms here are a small demo subset. Real use needs a licensed MedDRA dictionary; MeSH is the open stand-in.
- Background incidence rates in the signal examples are illustrative placeholders.
- No component is validated for regulated use, and none replaces a qualified safety physician.

## Data and references

ADE-Corpus-V2 (Gurulingappa et al., *J Biomed Inform* 2012) · BiomedBERT (Gu et al., *ACM Trans Comput Healthc* 2021; MIT licence) · openFDA FAERS · Naranjo et al., *Clin Pharmacol Ther* 1981 · WHO-UMC causality system · ICH E2A, E2D · Norén et al., *Stat Methods Med Res* 2013 · FDA DILI guidance 2009 (Hy's law) · Angelopoulos & Bates, arXiv:2107.07511 · PubMed and MeSH 2025, courtesy of the U.S. National Library of Medicine (use does not imply NLM endorsement) · Open-stack training text: 1,679 PubMed Central open-access case reports under CC BY / CC0, listed with licences in `benchmark/open_training_sources.json`.

## License

Copyright (C) 2026 Dhruv Akhilesh Sharma. Licensed under the GNU Affero General Public License v3.0 (see `LICENSE`). For a commercial licence, email dhruva.bioin@gmail.com.
