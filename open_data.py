#!/usr/bin/env python3
"""
Openly licensed training data for pvslm (replaces ADE-Corpus-V2, whose licence is unknown).

Source: PubMed Central open-access case reports published 2012-2020, kept ONLY when the
article licence is CC BY or CC0 (commercial use allowed with attribution). CC BY-NC, CC BY-ND
and publisher-specific open-access licences are dropped.

Labels: NLM MeSH indexing, same definition as the real-world test set (pubmed_realworld.py):
  positive = a Chemicals-and-Drugs heading tagged "adverse effects" AND an event tagged "chemically induced"
  negative = no adverse-effects / chemically-induced / poisoning / toxicity indexing
The real-world test set is 2021-2024, so training (2012-2020) cannot overlap it.

Attribution: benchmark/open_training_sources.json lists every PMCID, its licence URL and title.
Abstract text is cached in data/open_train/ (git-ignored) and re-downloadable.

Usage: python3 open_data.py build
"""

import json
import os
import random
import re
import sys
import time
import xml.etree.ElementTree as ET

from pubmed_realworld import EUTILS, _get, efetch, is_drug, mesh_trees

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "data", "open_train")
SOURCES = os.path.join(HERE, "benchmark", "open_training_sources.json")

BASE = '"case reports"[pt] AND hasabstract AND english[la] AND 2012:2020[dp] AND "pubmed pmc open access"[filter]'
POS_Q = BASE + ' AND "adverse effects"[sh] AND "chemically induced"[sh]'
NEG_Q = BASE + (' NOT "adverse effects"[sh] NOT "chemically induced"[sh] NOT "poisoning"[sh] NOT "toxicity"[sh]'
                ' NOT "drug-related side effects and adverse reactions"[mh]')
OK_LICENCE = re.compile(r"creativecommons\.org/(licenses/by/|publicdomain/zero/)", re.I)


os.makedirs(CACHE, exist_ok=True)


def search_all(term, cap=3000):
    data = json.loads(_get(EUTILS + "esearch.fcgi", {"db": "pubmed", "term": term, "retmax": cap, "retmode": "json"}))
    return data["esearchresult"]["idlist"]


def pmids_to_pmc(pmids):
    path = os.path.join(CACHE, "_pmc_ids.json")
    out = json.load(open(path)) if os.path.exists(path) else {}
    pmids = [p for p in pmids if p not in out]
    for i in range(0, len(pmids), 60):
        d = json.loads(_get(EUTILS + "elink.fcgi", {"dbfrom": "pubmed", "db": "pmc", "linkname": "pubmed_pmc",
                                                     "retmode": "json", "id": pmids[i:i + 60]}))
        # with repeated id params each linkset maps one PMID
        for ls in d.get("linksets", []):
            ids = ls.get("ids", [])
            dbs = ls.get("linksetdbs", [])
            if len(ids) == 1 and dbs and dbs[0].get("links"):
                out[str(ids[0])] = "PMC" + str(dbs[0]["links"][0])
        json.dump(out, open(path, "w"))
        time.sleep(0.4)
    return out


def licences(pmcids):
    path = os.path.join(CACHE, "_licences.json")
    out = json.load(open(path)) if os.path.exists(path) else {}
    todo = [p for p in pmcids if p not in out]
    for i in range(0, len(todo), 40):
        chunk = [p[3:] for p in todo[i:i + 40]]
        xml = _get(EUTILS + "efetch.fcgi", {"db": "pmc", "id": ",".join(chunk), "retmode": "xml"})
        for art in ET.fromstring(xml).iter("article"):
            pmc = None
            for aid in art.iter("article-id"):
                if aid.get("pub-id-type") in ("pmc", "pmcid"):
                    pmc = aid.text if aid.text.startswith("PMC") else "PMC" + aid.text
            lic = art.find(".//permissions/license")
            href = ""
            if lic is not None:
                href = next((v for k, v in lic.attrib.items() if k.endswith("href")), "") or ""
                if not href:
                    ext = lic.find(".//{http://www.w3.org/1999/xlink}ext-link") or lic.find(".//ext-link")
                    href = "".join(ext.attrib.get("{http://www.w3.org/1999/xlink}href", "")) if ext is not None else ""
                if not href:
                    txt = " ".join(lic.itertext())
                    m = re.search(r"https?://creativecommons\.org/[^\s)\"]+", txt)
                    href = m.group(0) if m else ""
            if pmc:
                out[pmc] = href
        for p in todo[i:i + 40]:
            out.setdefault(p, "")
        json.dump(out, open(path, "w"))
        time.sleep(0.4)
    return out


def build(n_each=1400, seed=11):
    rng = random.Random(seed)
    rows, sources = [], []
    for label, q in ((1, POS_Q), (0, NEG_Q)):
        ids = search_all(q)
        rng.shuffle(ids)
        ids = ids[: int(n_each * 1.8)]
        pmc = pmids_to_pmc(ids)
        lic = licences(list(pmc.values()))
        ok = [p for p in ids if p in pmc and OK_LICENCE.search(lic.get(pmc[p], ""))]
        print(f"label {label}: {len(ids)} sampled, {len(pmc)} in PMC, {len(ok)} CC BY / CC0")
        recs = efetch(ok)
        if label == 1:
            tree = mesh_trees([n for r in recs.values() for n in r["mesh_drugs"]])
        for p, r in recs.items():
            drugs = [n for n in r["mesh_drugs"] if is_drug(n, tree)] if label == 1 else r["mesh_drugs"]
            if label == 1 and not (drugs and r["mesh_events"]):
                continue
            if label == 0 and (r["mesh_drugs"] or r["mesh_events"]):
                continue
            if len(r["abstract"]) < 300:
                continue
            rows.append({"pmid": p, "pmcid": pmc[p], "label": label, "mesh_drugs": drugs, "mesh_events": r["mesh_events"]})
            sources.append({"pmcid": pmc[p], "pmid": p, "licence": lic[pmc[p]], "title": r["title"]})
            json.dump({"title": r["title"], "abstract": r["abstract"]}, open(os.path.join(CACHE, p + ".json"), "w"))
            if sum(1 for x in rows if x["label"] == label) >= n_each:
                break
    rng.shuffle(rows)
    cut = int(len(rows) * 0.85)
    for k, r in enumerate(rows):
        r["split"] = "train" if k < cut else "calibration"
    json.dump({"query_positive": POS_Q, "query_negative": NEG_Q, "seed": seed,
               "licences_allowed": "CC BY (any version), CC0", "items": rows, "sources": sources},
              open(SOURCES, "w"), indent=0)
    print(f"kept {len(rows)}: {sum(r['label'] for r in rows)} positive; train {cut}, calibration {len(rows) - cut}")


def load(split):
    d = json.load(open(SOURCES))
    out = []
    for r in d["items"]:
        if r["split"] == split:
            c = json.load(open(os.path.join(CACHE, r["pmid"] + ".json")))
            out.append({**r, "text": (c["title"].rstrip(".") + ". " + c["abstract"]).strip()})
    return out


if __name__ == "__main__":
    {"build": build}[sys.argv[1]]()
