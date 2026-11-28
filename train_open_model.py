#!/usr/bin/env python3
"""
Train the openly licensed report classifier.

Data: open_data.py (PMC case reports 2012-2020, CC BY / CC0 only, NLM MeSH labels).
Base: BiomedBERT (MIT licence). Task: does this case report describe a drug-induced event?
Input: title + abstract, truncated to --max-len tokens.

Unlike the ADE-Corpus sentence model, every training text here may be reused commercially
with attribution (benchmark/open_training_sources.json), so the resulting weights are not
restricted by an unknown licence.

Usage: python3 train_open_model.py [--epochs 2] [--max-len 256]
Output: artifacts/models/doc_open/
"""

import argparse
import json
import os
import random
import time

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from open_data import load
from train_ade_models import BASE_MODEL, batches, encode, set_seed

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "artifacts", "models", "doc_open")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--max-len", type=int, default=256)
    a = ap.parse_args()
    set_seed()
    torch.set_num_threads(os.cpu_count() or 2)
    os.makedirs(OUT, exist_ok=True)
    log = open(os.path.join(OUT, "train_log.txt"), "w", buffering=1)

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    rows = load("train")
    items = encode("cls", rows, tok, a.max_len)
    model = AutoModelForSequenceClassification.from_pretrained(BASE_MODEL, num_labels=2)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = a.epochs * ((len(items) + a.bs * a.accum - 1) // (a.bs * a.accum))
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    model.train()
    t0, step, micro = time.time(), 0, 0
    for ep in range(a.epochs):
        for _, ids, am, lab in batches(items, a.bs, shuffle=True):
            loss = model(input_ids=ids, attention_mask=am, labels=lab).loss / a.accum
            loss.backward()
            micro += 1
            if micro % a.accum:
                continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            step += 1
            if step % 5 == 0:
                log.write(f"epoch {ep + 1} step {step}/{steps} loss {loss.item():.4f} {time.time() - t0:.0f}s\n")
    model.save_pretrained(OUT)
    tok.save_pretrained(OUT)
    json.dump({"base_model": BASE_MODEL, "epochs": a.epochs, "batch": a.bs * a.accum, "max_len": a.max_len, "lr": a.lr,
               "n_train": len(items), "data": "open_data.py, CC BY / CC0 only", "minutes": round((time.time() - t0) / 60, 1)},
              open(os.path.join(OUT, "training.json"), "w"), indent=1)
    print("saved", OUT)


if __name__ == "__main__":
    main()
