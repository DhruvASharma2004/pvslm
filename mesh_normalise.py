#!/usr/bin/env python3
"""
Map free-text drug and event mentions to MeSH, NLM's open vocabulary.

MedDRA is the regulatory standard but needs a licence. MeSH is free (NLM terms: attribute
the source, do not imply endorsement), so pvslm uses it as the open coding layer:
  - drugs  -> MeSH descriptors in the Chemicals and Drugs branch (tree D), via supplementary
              concept records for brand / new drugs (pembrolizumab -> Antibodies, Monoclonal, Humanized)
              plus their pharmacological actions (-> Immune Checkpoint Inhibitors, Antineoplastic Agents)
  - events -> MeSH descriptors in Diseases (C) or Mental Disorders (F03)

Source files (public, downloaded once into data/mesh/, git-ignored):
  https://nlmpubs.nlm.nih.gov/projects/mesh/2025/asciimesh/d2025.bin   descriptors
  https://nlmpubs.nlm.nih.gov/projects/mesh/2025/asciimesh/c2025.bin   supplementary concepts

Usage: python3 mesh_normalise.py download
"""

import json
import os
import re
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
DIR = os.path.join(HERE, "data", "mesh")
INDEX = os.path.join(DIR, "index.json")
YEAR = 2025
BASE = f"https://nlmpubs.nlm.nih.gov/projects/mesh/{YEAR}/asciimesh/"


def norm(t):
    t = t.lower().replace("-", " ")
    t = re.sub(r"[^a-z0-9 ]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _records(path):
    rec = {}
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if line == "*NEWRECORD":
                if rec:
                    yield rec
                rec = {}
            elif " = " in line:
                k, v = line.split(" = ", 1)
                rec.setdefault(k, []).append(v)
    if rec:
        yield rec


def download():
    os.makedirs(DIR, exist_ok=True)
    for p in ("d", "c"):
        dst = os.path.join(DIR, f"{p}.bin")
        if not os.path.exists(dst):
            urllib.request.urlretrieve(f"{BASE}{p}{YEAR}.bin", dst)
        with open(dst, "rb") as f:
            if not f.read(12).startswith(b"*NEWRECORD"):
                os.remove(dst)
                raise RuntimeError(f"{p}{YEAR}.bin did not download as MeSH ASCII; check {BASE}")
    build_index(YEAR)


def _ref(h, name2ui):
    """'*D061067-Antibodies, Monoclonal, Humanized/therapeutic use' or a bare heading name -> descriptor UI."""
    h = h.lstrip("*").split("/")[0]
    m = re.match(r"(D\d{6,9})-", h)
    return m.group(1) if m else name2ui.get(h)


def build_index(year):
    desc, terms = {}, {}
    name2ui = {}
    for r in _records(os.path.join(DIR, "d.bin")):
        ui, mh = r["UI"][0], r["MH"][0]
        desc[ui] = {"name": mh, "trees": r.get("MN", [])}
        name2ui[mh] = ui
        for t in [mh] + [e.split("|")[0] for e in r.get("ENTRY", []) + r.get("PRINT ENTRY", [])]:
            terms.setdefault(norm(t), [])
            if ui not in terms[norm(t)]:
                terms[norm(t)].append(ui)
    for r in _records(os.path.join(DIR, "c.bin")):
        mapped = [_ref(h, name2ui) for h in r.get("HM", [])]
        actions = [_ref(h, name2ui) for h in r.get("PA", [])]
        uis = [u for u in mapped if u]
        if not uis:
            continue
        cui = r["UI"][0]
        desc[cui] = {"name": r["NM"][0], "trees": [], "maps_to": uis, "actions": [a for a in actions if a]}
        for t in [r["NM"][0]] + [s.split("|")[0] for s in r.get("SY", [])]:
            terms.setdefault(norm(t), [])
            if cui not in terms[norm(t)]:
                terms[norm(t)].append(cui)
    # pharmacological actions for descriptors too
    for r in _records(os.path.join(DIR, "d.bin")):
        if r.get("PA"):
            desc[r["UI"][0]]["actions"] = [u for u in (_ref(a, name2ui) for a in r["PA"]) if u]
    json.dump({"year": year, "desc": desc, "terms": terms}, open(INDEX, "w"))
    print(f"MeSH {year}: {len(desc)} records, {len(terms)} terms")


class Mesh:
    def __init__(self):
        d = json.load(open(INDEX))
        self.year, self.desc, self.terms = d["year"], d["desc"], d["terms"]
        self.name2ui = {v["name"]: k for k, v in self.desc.items() if k.startswith("D")}

    def trees(self, ui):
        return self.desc.get(ui, {}).get("trees", [])

    def expand(self, ui):
        """Descriptor UIs this record stands for: itself (if a descriptor), mapped headings, actions."""
        r = self.desc.get(ui, {})
        out = [ui] if ui.startswith("D") else []
        out += r.get("maps_to", [])
        for u in list(out):
            out += self.desc.get(u, {}).get("actions", [])
        out += r.get("actions", [])
        return list(dict.fromkeys(out))

    def _branch_ok(self, ui, branch):
        uis = self.expand(ui)
        prefixes = ("D",) if branch == "drug" else ("C", "F03")
        return any(t.startswith(prefixes) for u in uis for t in self.trees(u))

    def lookup(self, text, branch):
        """Exact term match first, then the longest word n-gram inside the mention."""
        n = norm(text)
        cands = [n, n[:-1] if n.endswith("s") else n]
        words = n.split()
        for size in range(len(words) - 1, 0, -1):
            cands += [" ".join(words[i:i + size]) for i in range(len(words) - size + 1)]
        for c in cands:
            for ui in self.terms.get(c, []):
                if self._branch_ok(ui, branch):
                    return ui
        return None

    def code(self, text, branch):
        ui = self.lookup(text, branch)
        if not ui:
            return None
        main = ui if ui.startswith("D") else (self.desc[ui].get("maps_to") or [ui])[0]
        return {"mesh_ui": main, "mesh_term": self.desc[main]["name"], "matched_record": self.desc[ui]["name"]}

    def related(self, ui, gold_name):
        """True if the coded record is the gold heading, a narrower term of it, or has it as an action."""
        g = self.name2ui.get(gold_name)
        if not g:
            return False
        gtrees = self.trees(g)
        for u in self.expand(ui):
            if u == g:
                return True
            if any(t.startswith(gt + ".") for t in self.trees(u) for gt in gtrees):
                return True
        return False


if __name__ == "__main__":
    {"download": download}[sys.argv[1]]()


# ---- dictionary extraction (replaces the ADE-Corpus-trained extractor; no training data needed) ----
GENERIC = {"disease", "diseases", "syndrome", "disorder", "disorders", "pain", "infection", "infections",
           "neoplasms", "tumor", "tumour", "cancer", "lesion", "lesions", "drug", "drugs", "therapy",
           "pharmaceutical preparations", "patient", "patients", "case", "report", "death", "recurrence",
           "pathologic processes", "signs and symptoms", "inflammation", "toxicity", "water", "oxygen",
           "agents", "vitamins", "hormones", "medication", "treatment", "dose", "control", "lead", "co"}


def _ok_branch(m, ui, branch):
    return m._branch_ok(ui, branch)


def find_mentions(m, text, branch, max_len=6):
    """Greedy longest-match of MeSH terms (with synonyms) in text. Returns [{text, mesh_ui, mesh_term, start}]."""
    toks = [(mt.group(0), mt.start()) for mt in re.finditer(r"[A-Za-z0-9']+", text)]
    out, i = [], 0
    while i < len(toks):
        hit = None
        for n in range(min(max_len, len(toks) - i), 0, -1):
            span = " ".join(t for t, _ in toks[i:i + n])
            key = norm(span)
            if len(key) < 4 or key in GENERIC:
                continue
            for ui in m.terms.get(key, []):
                if _ok_branch(m, ui, branch):
                    main = ui if ui.startswith("D") else (m.desc[ui].get("maps_to") or [ui])[0]
                    if branch == "event" and all(t.count(".") < 1 for t in m.trees(main)):
                        continue  # top-level categories ("Neoplasms") are too generic
                    hit = (n, {"text": span, "mesh_ui": main, "record_ui": ui, "mesh_term": m.desc[main]["name"],
                               "start": toks[i][1]})
                    break
            if hit:
                break
        if hit:
            out.append(hit[1])
            i += hit[0]
        else:
            i += 1
    return out
