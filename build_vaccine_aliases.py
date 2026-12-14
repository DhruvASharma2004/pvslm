#!/usr/bin/env python3
"""
Vaccine brand and lay names -> MeSH vaccine headings, from the VAERS 2023 VAERSVAX table only
(benchmark/v3_protocol.md).

  python3 build_vaccine_aliases.py 2023VAERSData   # -> vaccine_aliases.json
"""

import csv
import json
import os
import re
import sys

from mesh_normalise import Mesh, norm

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "vaccine_aliases.json")

HEADING = {
    "COVID-19 Vaccines": "D000086663", "Herpes Zoster Vaccine": "D053061", "Influenza Vaccines": "D007252",
    "Respiratory Syncytial Virus Vaccines": "D022261", "Papillomavirus Vaccines": "D053918",
    "Diphtheria-Tetanus-acellular Pertussis Vaccines": "D022681", "Diphtheria-Tetanus Vaccine": "D022422",
    "Hepatitis A Vaccines": "D022362", "Hepatitis B Vaccines": "D017325", "Chickenpox Vaccine": "D019433",
    "Meningococcal Vaccines": "D022401", "Measles-Mumps-Rubella Vaccine": "D022542",
    "Pneumococcal Vaccines": "D022242", "Haemophilus Vaccines": "D018073", "Rotavirus Vaccines": "D022243",
    "Poliovirus Vaccine, Inactivated": "D011054", "Smallpox Vaccine": "D012900", "Rabies Vaccines": "D011819",
    "Typhoid-Paratyphoid Vaccines": "D014436", "Yellow Fever Vaccine": "D022341", "Anthrax Vaccines": "D022122",
}
EXACT = {"VARZOS": "Herpes Zoster Vaccine", "RSV": "Respiratory Syncytial Virus Vaccines", "TD": "Diphtheria-Tetanus Vaccine",
         "HEPA": "Hepatitis A Vaccines", "HEPAB": "Hepatitis A Vaccines", "HEP": "Hepatitis B Vaccines",
         "VARCEL": "Chickenpox Vaccine", "MNQ": "Meningococcal Vaccines", "MENB": "Meningococcal Vaccines",
         "MEN": "Meningococcal Vaccines", "MMR": "Measles-Mumps-Rubella Vaccine", "MMRV": "Measles-Mumps-Rubella Vaccine",
         "PPV": "Pneumococcal Vaccines", "HIBV": "Haemophilus Vaccines", "IPV": "Poliovirus Vaccine, Inactivated",
         "SMALLMNK": "Smallpox Vaccine", "RAB": "Rabies Vaccines", "TYP": "Typhoid-Paratyphoid Vaccines",
         "YF": "Yellow Fever Vaccine", "ANTH": "Anthrax Vaccines"}
PREFIX = [("COVID19", "COVID-19 Vaccines"), ("FLU", "Influenza Vaccines"), ("HPV", "Papillomavirus Vaccines"),
          ("TDAP", "Diphtheria-Tetanus-acellular Pertussis Vaccines"), ("DTAP", "Diphtheria-Tetanus-acellular Pertussis Vaccines"),
          ("DTP", "Diphtheria-Tetanus-acellular Pertussis Vaccines"), ("PNC", "Pneumococcal Vaccines"), ("RV", "Rotavirus Vaccines")]
FIXED = {"moderna": "COVID-19 Vaccines", "pfizer-biontech": "COVID-19 Vaccines", "biontech": "COVID-19 Vaccines",
         "covid vaccine": "COVID-19 Vaccines", "covid shot": "COVID-19 Vaccines", "covid booster": "COVID-19 Vaccines",
         "covid-19 vaccine": "COVID-19 Vaccines", "covid-19 booster": "COVID-19 Vaccines",
         "flu shot": "Influenza Vaccines", "flu vaccine": "Influenza Vaccines",
         "shingles shot": "Herpes Zoster Vaccine", "shingles vaccine": "Herpes Zoster Vaccine",
         "rsv shot": "Respiratory Syncytial Virus Vaccines", "rsv vaccine": "Respiratory Syncytial Virus Vaccines",
         "tetanus shot": "Diphtheria-Tetanus Vaccine",
         "pneumonia shot": "Pneumococcal Vaccines", "pneumonia vaccine": "Pneumococcal Vaccines"}
SKIP = {"NO BRAND NAME", "UNKNOWN", "OTHER", "FOREIGN"}


def heading(vax_type):
    if vax_type in EXACT:
        return EXACT[vax_type]
    return next((h for p, h in PREFIX if vax_type.startswith(p)), None)


def brand(vax_name):
    inner = re.findall(r"\(([^()]*)\)", vax_name)
    return inner[-1].strip() if inner else None


def main(folder):
    csv.field_size_limit(10 ** 8)
    M = Mesh()
    seen = {}
    with open(os.path.join(folder, "2023VAERSVAX.csv"), encoding="latin-1", newline="") as fh:
        for r in csv.DictReader(fh):
            h = heading(r["VAX_TYPE"])
            b = brand(r["VAX_NAME"])
            if not h or not b or b.upper() in SKIP:
                continue
            key = norm(b)
            if len(key) < 4 or key in M.terms:
                continue
            seen.setdefault(key, set()).add(h)
    aliases = {k: HEADING[next(iter(v))] for k, v in sorted(seen.items()) if len(v) == 1}
    dropped = sorted(k for k, v in seen.items() if len(v) > 1)
    for k, h in FIXED.items():
        aliases[norm(k)] = HEADING[h]
    json.dump({"source": "VAERS 2023 VAERSVAX brand names + fixed lay terms (benchmark/v3_protocol.md)",
               "dropped_ambiguous": dropped, "aliases": aliases}, open(OUT, "w"), indent=1, sort_keys=True)
    print(len(aliases), "aliases;", "dropped:", dropped)


if __name__ == "__main__":
    main(sys.argv[1])
