# Spontaneous-report retraining (v2) and VAERS 2024 test: protocol

Written and committed before any v2 training run. The 2023 VAERS test (`vaers_protocol.md`) showed the
open classifier scores case-report writing style, not whether a reaction happened (AUROC 0.20).

## Training data

- All of the existing open training split (`open_data.load("train")`, 1,427 CC BY / CC0 PMC case reports).
- VAERS 2023 reports labelled with the rules in `vaers_protocol.md` (reaction / not a reaction, at least
  50 characters of text), **excluding the 750 IDs in `vaers_testset.json`**.
- Balanced by who wrote the report, so style cannot stand in for the label: 400 reaction and 400
  non-reaction reports written by manufacturers (SPLTTYPE present), and 400 + 400 written directly.
  `random.Random(2027).sample` over IDs sorted ascending. VAERS input text is `". " + SYMPTOM_TEXT`,
  exactly what `OpenEngine.process("", text)` scores.
- A separate calibration set drawn the same way: 100 per cell (400 VAERS), plus the existing open
  calibration split (252 PMC reports).

## Model

Same recipe as `train_open_model.py` (BiomedBERT, 2 epochs, batch 16, lr 3e-5, max length 256, seed as
shipped). Output: `artifacts/models/doc_open_v2/`. Conformal calibration uses the combined calibration set.
Closing threshold: the largest of 0.5, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001 that closes no
reaction report in the combined calibration set; 0.001 if none qualifies.

## Seriousness rules (v2)

A separate rule set (`seriousness_v2`), developed only on VAERS 2023 reports outside the 750 test IDs.
The original `RuleBasedBaseline` is not changed, so earlier results stay reproducible.

## Tests, in this order

1. VAERS 2023 held-out: the same 750 reports and measures as `vaers.json` (never trained on, same year).
2. PubMed open test: the same 210 reports and measures as `realworld_open.json` (regression check).
3. VAERS 2024 (out-of-year, never seen): 500 reaction + 250 non-reaction reports, labelled and sampled
   exactly as in `vaers_protocol.md`, seed 2028. Same measures, including seriousness v1 and v2.

## When v2 becomes the default

Only if all hold; otherwise the current model stays default and the results are published anyway.

- VAERS 2024: AUROC at least 0.85, and at most 2% of reaction reports wrongly closed (10 of 500).
- PubMed open test: F1 at least 0.90, and at most 2 of 109 reaction reports wrongly closed.
