#!/usr/bin/env python3
"""
PV-SLM: public training data for the first trained models

Dataset: ADE-Corpus-V2 (Gurulingappa H et al. Development of a benchmark corpus to support the
automatic extraction of drug-related adverse effects from medical case reports. J Biomed Inform.
2012;45(5):885-92). About 23,500 sentences from PubMed case reports, each labelled by experts as
describing an adverse drug event or not, plus about 6,800 annotated drug -> adverse-effect pairs
with character offsets. Hugging Face id: ade-benchmark-corpus/ade_corpus_v2.

Splits are made on the UNIQUE SENTENCE TEXT (hashed), so a sentence that appears several times
(once per drug-effect pair) can never sit in both training and test. The same split is used for
both tasks.
  train 70% | calibration 10% (for conformal prediction, never trained on) | test 20%
"""

import hashlib
import json
import os
from collections import defaultdict
from typing import Dict, List

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "artifacts", "ade_data")


def split_of(text: str) -> str:
    h = int(hashlib.sha256(text.strip().lower().encode()).hexdigest(), 16) % 100
    return "train" if h < 70 else "calibration" if h < 80 else "test"


def build() -> Dict[str, int]:
    from datasets import load_dataset
    cls = load_dataset("ade-benchmark-corpus/ade_corpus_v2", "Ade_corpus_v2_classification")["train"]
    rel = load_dataset("ade-benchmark-corpus/ade_corpus_v2", "Ade_corpus_v2_drug_ade_relation")["train"]

    # Sentence classification: de-duplicate on text; a sentence is positive if any copy is.
    label: Dict[str, int] = {}
    for r in cls:
        t = r["text"].strip()
        label[t] = max(label.get(t, 0), int(r["label"]))

    # Span extraction: merge all drug and effect spans per sentence.
    spans: Dict[str, set] = defaultdict(set)
    for r in rel:
        t = r["text"]
        ix = r["indexes"]
        for kind in ("drug", "effect"):
            for s, e in zip(ix[kind]["start_char"], ix[kind]["end_char"]):
                spans[t].add((int(s), int(e), kind.upper()))

    os.makedirs(DATA_DIR, exist_ok=True)
    counts = defaultdict(int)
    files = {f"{task}_{sp}": open(os.path.join(DATA_DIR, f"{task}_{sp}.jsonl"), "w")
             for task in ("cls", "ner") for sp in ("train", "calibration", "test")}
    for t, y in label.items():
        sp = split_of(t)
        files[f"cls_{sp}"].write(json.dumps({"text": t, "label": y}) + "\n")
        counts[f"cls_{sp}"] += 1
    for t, ss in spans.items():
        sp = split_of(t.strip())
        files[f"ner_{sp}"].write(json.dumps({"text": t, "spans": sorted(ss)}) + "\n")
        counts[f"ner_{sp}"] += 1
    for f in files.values():
        f.close()
    pos = sum(label.values())
    counts["cls_unique_sentences"] = len(label)
    counts["cls_positive"] = pos
    with open(os.path.join(DATA_DIR, "manifest.json"), "w") as fh:
        json.dump(dict(counts), fh, indent=2)
    return dict(counts)


def load(name: str) -> List[dict]:
    with open(os.path.join(DATA_DIR, f"{name}.jsonl")) as fh:
        return [json.loads(l) for l in fh]


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
