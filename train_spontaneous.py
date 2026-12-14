#!/usr/bin/env python3
"""
v2 report classifier: the open training data plus VAERS 2023 spontaneous reports, balanced by who wrote
the report so writing style cannot stand in for the label. Follows benchmark/spontaneous_v2_protocol.md.

  python3 train_spontaneous.py build 2023VAERSData   # IDs -> benchmark/vaers_train_v2.json
  python3 train_spontaneous.py train 2023VAERSData   # -> artifacts/models/doc_open_v2/
  python3 train_spontaneous.py calibrate 2023VAERSData   # closing threshold -> doc_open_v2/calibration.json
"""

import json
import os
import random
import sys
import time

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

HERE = os.path.dirname(os.path.abspath(__file__))
IDS = os.path.join(HERE, "benchmark", "vaers_train_v2.json")
OUT = os.path.join(HERE, "artifacts", "models", "doc_open_v2")
CANDIDATES = [0.5, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001]


def vaers_text(t):
    return ". " + t


def build(folder):
    from evaluate_vaers import label, read, TESTSET
    data, pts, _ = read(folder)
    test = {it["vaers_id"] for it in json.load(open(TESTSET))["items"]}
    cells = {}
    for i, r in data.items():
        terms = pts.get(i)
        if i in test or not terms or len(r["SYMPTOM_TEXT"].strip()) < 50:
            continue
        lab = label(terms)
        if lab is None:
            continue
        cells.setdefault((lab, bool(r["SPLTTYPE"].strip())), []).append(i)
    rng = random.Random(2027)
    out = {"train": [], "calibration": [], "eligible": {}}
    for key in sorted(cells):
        ids = rng.sample(sorted(cells[key], key=int), 500)
        name = f"{'reaction' if key[0] else 'not_reaction'}_{'manufacturer' if key[1] else 'direct'}"
        out["eligible"][name] = len(cells[key])
        out["train"] += [{"vaers_id": i, "label": key[0], "cell": name} for i in ids[:400]]
        out["calibration"] += [{"vaers_id": i, "label": key[0], "cell": name} for i in ids[400:]]
    json.dump(out, open(IDS, "w"), indent=0)
    print({k: v for k, v in out["eligible"].items()}, len(out["train"]), len(out["calibration"]))


def rows(folder, split):
    from evaluate_vaers import read
    from open_data import load
    data, _, _ = read(folder)
    v = [{"text": vaers_text(data[x["vaers_id"]]["SYMPTOM_TEXT"]), "label": x["label"]}
         for x in json.load(open(IDS))[split]]
    return load(split) + v


def train(folder, epochs=2, bs=4, accum=4, lr=3e-5, max_len=256):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
    from train_ade_models import BASE_MODEL, batches, encode, set_seed
    set_seed()
    torch.set_num_threads(os.cpu_count() or 2)
    os.makedirs(OUT, exist_ok=True)
    log = open(os.path.join(OUT, "train_log.txt"), "w", buffering=1)
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    data = rows(folder, "train")
    items = encode("cls", data, tok, max_len)
    model = AutoModelForSequenceClassification.from_pretrained(BASE_MODEL, num_labels=2)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * ((len(items) + bs * accum - 1) // (bs * accum))
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    model.train()
    t0, step, micro = time.time(), 0, 0
    for ep in range(epochs):
        for _, ids, am, lab in batches(items, bs, shuffle=True):
            loss = model(input_ids=ids, attention_mask=am, labels=lab).loss / accum
            loss.backward()
            micro += 1
            if micro % accum:
                continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            step += 1
            if step % 5 == 0:
                log.write(f"epoch {ep + 1} step {step}/{steps} loss {loss.item():.4f} {time.time() - t0:.0f}s\n")
    model.save_pretrained(OUT)
    tok.save_pretrained(OUT)
    json.dump({"base_model": BASE_MODEL, "epochs": epochs, "batch": bs * accum, "max_len": max_len, "lr": lr,
               "n_train": len(items), "n_vaers": len(items) - len([1 for _ in __import__("open_data").load("train")]),
               "data": "open_data.py (CC BY / CC0) + VAERS 2023 (public domain), source-balanced",
               "minutes": round((time.time() - t0) / 60, 1)}, open(os.path.join(OUT, "training.json"), "w"), indent=1)
    print("saved", OUT)


def calibrate(folder):
    from open_engine import OpenEngine
    eng = OpenEngine(model=OUT, calibration_rows=rows(folder, "calibration"))
    cal = eng.calibration_rows
    p = eng.calibration_scores
    ok = [t for t in CANDIDATES if not any(v < t for v, r in zip(p, cal) if r["label"])]
    close_p = max(ok) if ok else 0.001
    json.dump({"close_p": close_p, "any_candidate_qualified": bool(ok),
               "reaction_reports_below_close_p": sum(v < close_p for v, r in zip(p, cal) if r["label"]),
               "n_calibration": len(cal), "n_calibration_reaction": sum(r["label"] for r in cal),
               "scores": [[round(v, 6), r["label"]] for v, r in zip(p, cal)],
               "rule": "largest candidate that closes no reaction report in the calibration set; 0.001 if none qualifies"},
              open(os.path.join(OUT, "calibration.json"), "w"), indent=1)
    print("close_p", close_p)


if __name__ == "__main__":
    {"build": build, "train": train, "calibrate": calibrate}[sys.argv[1]](sys.argv[2])
