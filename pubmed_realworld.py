#!/usr/bin/env python3
"""
Real-world test set: published case reports from PubMed, labelled by NLM indexers.

Why this design
- Real narratives, written by clinicians, not by the author of this repository.
- Gold labels come from MeSH indexing done by NLM staff: a drug tagged "/adverse effects"
  is a suspect drug, a condition tagged "/chemically induced" is the drug-induced event.
- Published 2021-2024, after ADE-Corpus-V2 (2012) was built, so no training overlap.
- Abstracts are copyrighted: the repository stores only PMIDs and MeSH labels
  (benchmark/pubmed_testset.json). Text is downloaded from NCBI at run time into
  data/pubmed_cache/ which is git-ignored.

Positives: case reports with at least one "/adverse effects" drug AND one "/chemically induced" event.
Negatives: case reports with no adverse-effects, chemically-induced, poisoning or toxicity
indexing. Negatives still mention drugs (treatment), which is the realistic hard case.

Usage:
  python3 pubmed_realworld.py build     # pick PMIDs, write benchmark/pubmed_testset.json
  python3 pubmed_realworld.py fetch     # download abstracts for those PMIDs into the cache
"""

import json
import os
import random
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
TESTSET = os.path.join(HERE, "benchmark", "pubmed_testset.json")
CACHE = os.path.join(HERE, "data", "pubmed_cache")
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"

POS_Q = ('"case reports"[pt] AND "adverse effects"[sh] AND "chemically induced"[sh] '
         'AND hasabstract AND english[la] AND 2021:2024[dp]')
NEG_Q = ('"case reports"[pt] AND hasabstract AND english[la] AND 2021:2024[dp] '
         'NOT "adverse effects"[sh] NOT "chemically induced"[sh] NOT "poisoning"[sh] '
         'NOT "toxicity"[sh] NOT "drug-related side effects and adverse reactions"[mh]')


def _get(url, params):
    q = urllib.parse.urlencode(params, doseq=True)
    for attempt in range(8):
        try:
            with urllib.request.urlopen(url + "?" + q, timeout=60) as r:
                return r.read()
        except Exception:
            time.sleep(3 + attempt * 4)
    raise RuntimeError("NCBI request failed: " + url)


def search(term, n=2000):
    data = json.loads(_get(EUTILS + "esearch.fcgi", {"db": "pubmed", "term": term, "retmax": n,
                                                      "retmode": "json", "sort": "pub_date"}))
    return data["esearchresult"]["idlist"]


def efetch(pmids):
    out = {}
    for i in range(0, len(pmids), 100):
        xml = _get(EUTILS + "efetch.fcgi", {"db": "pubmed", "id": ",".join(pmids[i:i + 100]), "retmode": "xml"})
        for art in ET.fromstring(xml).iter("PubmedArticle"):
            pmid = art.findtext(".//PMID")
            title = "".join(art.find(".//ArticleTitle").itertext()) if art.find(".//ArticleTitle") is not None else ""
            abst = " ".join("".join(a.itertext()) for a in art.iter("AbstractText"))
            drugs, events = [], []
            for mh in art.iter("MeshHeading"):
                d = mh.find("DescriptorName")
                quals = [q.text for q in mh.findall("QualifierName")]
                if "adverse effects" in quals:
                    drugs.append(d.text)
                if "chemically induced" in quals:
                    events.append(d.text)
            out[pmid] = {"title": title, "abstract": abst, "mesh_drugs": drugs, "mesh_events": events}
        time.sleep(0.4)
    return out


MESH_TREE = os.path.join(HERE, "benchmark", "mesh_tree.json")


def mesh_trees(names):
    """MeSH tree numbers per heading (public NLM data), cached in benchmark/mesh_tree.json."""
    tree = json.load(open(MESH_TREE)) if os.path.exists(MESH_TREE) else {}
    for n in sorted(set(names) - set(tree)):
        ids = json.loads(_get(EUTILS + "esearch.fcgi", {"db": "mesh", "term": f'"{n}"[MH]', "retmode": "json"}))["esearchresult"]["idlist"]
        t = []
        if ids:
            rec = json.loads(_get(EUTILS + "esummary.fcgi", {"db": "mesh", "id": ids[0], "retmode": "json"}))["result"][ids[0]]
            t = [l.get("treenum", "") for l in rec.get("ds_idxlinks", [])]
        tree[n] = t
        time.sleep(0.5)
        json.dump(tree, open(MESH_TREE, "w"), indent=0, sort_keys=True)
    return tree


def is_drug(name, tree):
    # D = Chemicals and Drugs branch; excludes procedures, devices, behaviours
    return any(t.startswith("D") for t in tree.get(name, []))


def build(n_each=150, seed=7):
    rng = random.Random(seed)
    pos_ids, neg_ids = search(POS_Q), search(NEG_Q)
    pos = efetch(rng.sample(pos_ids, min(len(pos_ids), n_each * 2)))
    neg = efetch(rng.sample(neg_ids, min(len(neg_ids), n_each * 2)))
    tree = mesh_trees([n for r in pos.values() for n in r["mesh_drugs"]])
    for r in pos.values():
        r["mesh_drugs"] = [n for n in r["mesh_drugs"] if is_drug(n, tree)]
    keep_pos = [p for p, r in pos.items() if r["mesh_drugs"] and r["mesh_events"] and len(r["abstract"]) > 400][:n_each]
    keep_neg = [p for p, r in neg.items() if not r["mesh_drugs"] and not r["mesh_events"] and len(r["abstract"]) > 400][:n_each]
    items = ([{"pmid": p, "label": 1, "mesh_drugs": pos[p]["mesh_drugs"], "mesh_events": pos[p]["mesh_events"]} for p in keep_pos] +
             [{"pmid": p, "label": 0, "mesh_drugs": [], "mesh_events": []} for p in keep_neg])
    rng.shuffle(items)
    # first 30% is a tuning split for document-level aggregation; the rest is never looked at while tuning
    cut = int(len(items) * 0.3)
    for k, it in enumerate(items):
        it["split"] = "tune" if k < cut else "test"
    os.makedirs(os.path.dirname(TESTSET), exist_ok=True)
    with open(TESTSET, "w") as f:
        json.dump({"source": "PubMed case reports 2021-2024, MeSH-indexed by NLM",
                   "positive_query": POS_Q, "negative_query": NEG_Q, "seed": seed, "items": items}, f, indent=1)
    print(f"positives {len(keep_pos)}, negatives {len(keep_neg)}, tune {cut}, test {len(items) - cut}")


def fetch():
    items = json.load(open(TESTSET))["items"]
    os.makedirs(CACHE, exist_ok=True)
    need = [it["pmid"] for it in items if not os.path.exists(os.path.join(CACHE, it["pmid"] + ".json"))]
    got = efetch(need) if need else {}
    for p, r in got.items():
        json.dump({"title": r["title"], "abstract": r["abstract"]}, open(os.path.join(CACHE, p + ".json"), "w"))
    print(f"cached {len(items) - len(need) + len(got)}/{len(items)}")


def load():
    items = json.load(open(TESTSET))["items"]
    for it in items:
        c = json.load(open(os.path.join(CACHE, it["pmid"] + ".json")))
        it["title"], it["abstract"] = c["title"], c["abstract"]
    return items


if __name__ == "__main__":
    {"build": build, "fetch": fetch}[sys.argv[1]]()
