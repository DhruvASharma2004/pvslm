#!/usr/bin/env python3
"""
PV-SLM: fine-tune the first trained models (CPU-friendly)

Two models on ADE-Corpus-V2 (see ade_data.py), both starting from BiomedBERT
(microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract, ~110M parameters, pretrained on PubMed):
  cls  - does this sentence describe an adverse drug event? (sequence classification)
  ner  - which words are the DRUG and which are the adverse EFFECT? (token classification, BIO)

This is the small, CPU-trainable version of the proposal. The 8B QLoRA scaffold in
train_pv_slm.py is unchanged and still needs a GPU.

Usage:
  python3 train_ade_models.py cls  [--epochs 1] [--max-train N]
  python3 train_ade_models.py ner  [--epochs 3]
Progress is written to artifacts/models/<task>/train_log.txt.
"""

import argparse
import json
import math
import os
import random
import time

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import torch
from transformers import (AutoModelForSequenceClassification, AutoModelForTokenClassification,
                          AutoTokenizer, get_linear_schedule_with_warmup)

from ade_data import load

BASE_MODEL = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract"
HERE = os.path.dirname(os.path.abspath(__file__))
NER_LABELS = ["O", "B-DRUG", "I-DRUG", "B-EFFECT", "I-EFFECT"]
SEED = 13


def set_seed(s: int = SEED):
    random.seed(s)
    torch.manual_seed(s)


def bio_labels(spans, offsets):
    """Character spans -> BIO label id per token. B = token starts at the span start,
    I = any later token inside the span. Special tokens get -100 (ignored by the loss)."""
    labels = []
    for (s, e) in offsets:
        if s == e:
            labels.append(-100)
            continue
        tag = "O"
        for (ss, se, kind) in spans:
            if s >= ss and e <= se:
                tag = ("B-" if s == ss else "I-") + kind
                break
        labels.append(NER_LABELS.index(tag))
    return labels


def encode(task, rows, tok, max_len):
    out = []
    for r in rows:
        enc = tok(r["text"], truncation=True, max_length=max_len, return_offsets_mapping=task == "ner")
        item = {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}
        if task == "cls":
            item["labels"] = r["label"]
        else:
            labs = bio_labels([tuple(x) for x in r["spans"]], enc["offset_mapping"])
            item["labels"] = labs
        out.append(item)
    return out


def batches(items, bs, shuffle):
    idx = sorted(range(len(items)), key=lambda i: len(items[i]["input_ids"]))
    chunks = [idx[i:i + bs] for i in range(0, len(idx), bs)]
    if shuffle:
        random.shuffle(chunks)
    for ch in chunks:
        L = max(len(items[i]["input_ids"]) for i in ch)
        ids = torch.tensor([items[i]["input_ids"] + [0] * (L - len(items[i]["input_ids"])) for i in ch])
        am = torch.tensor([items[i]["attention_mask"] + [0] * (L - len(items[i]["attention_mask"])) for i in ch])
        if isinstance(items[ch[0]]["labels"], list):
            lab = torch.tensor([items[i]["labels"] + [-100] * (L - len(items[i]["labels"])) for i in ch])
        else:
            lab = torch.tensor([items[i]["labels"] for i in ch])
        yield ch, ids, am, lab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["cls", "ner"])
    ap.add_argument("--epochs", type=float, default=None)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--max-train", type=int, default=0)
    a = ap.parse_args()
    epochs = a.epochs or (1 if a.task == "cls" else 3)
    set_seed()
    torch.set_num_threads(os.cpu_count() or 2)

    out_dir = os.path.join(HERE, "artifacts", "models", a.task)
    os.makedirs(out_dir, exist_ok=True)
    log = open(os.path.join(out_dir, "train_log.txt"), "w", buffering=1)

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    rows = load(f"{a.task}_train")
    random.shuffle(rows)
    if a.max_train:
        rows = rows[:a.max_train]
    items = encode(a.task, rows, tok, a.max_len)

    if a.task == "cls":
        model = AutoModelForSequenceClassification.from_pretrained(BASE_MODEL, num_labels=2)
    else:
        model = AutoModelForTokenClassification.from_pretrained(
            BASE_MODEL, num_labels=len(NER_LABELS),
            id2label=dict(enumerate(NER_LABELS)), label2id={l: i for i, l in enumerate(NER_LABELS)})
    model.train()
    steps_per_epoch = math.ceil(len(items) / a.bs)
    total = int(steps_per_epoch * epochs)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sch = get_linear_schedule_with_warmup(opt, int(0.06 * total), total)

    t0, step = time.time(), 0
    log.write(f"task={a.task} train_rows={len(items)} epochs={epochs} steps={total}\n")
    while step < total:
        for _, ids, am, lab in batches(items, a.bs, shuffle=True):
            loss = model(input_ids=ids, attention_mask=am, labels=lab).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step(); opt.zero_grad()
            step += 1
            if step % 10 == 0 or step == total:
                el = time.time() - t0
                log.write(f"step {step}/{total} loss {loss.item():.4f} elapsed {el/60:.1f} min "
                          f"eta {el/step*(total-step)/60:.1f} min\n")
            if step >= total:
                break

    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    with open(os.path.join(out_dir, "training_config.json"), "w") as fh:
        json.dump({"base_model": BASE_MODEL, "task": a.task, "train_rows": len(items), "epochs": epochs,
                   "batch_size": a.bs, "lr": a.lr, "max_len": a.max_len, "seed": SEED,
                   "minutes": round((time.time() - t0) / 60, 1), "device": "cpu"}, fh, indent=2)
    log.write("DONE\n")


if __name__ == "__main__":
    main()
