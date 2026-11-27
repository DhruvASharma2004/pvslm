#!/usr/bin/env python3
"""
PV-SLM concept prototype
Module 9: Live FAERS counts from openFDA

Fetches the four counts a disproportionality analysis needs, straight from the openFDA
drug/event API, so signal statistics use today's data instead of a frozen snapshot:
  n_drug_event  reports mentioning the drug AND the event
  n_drug        reports mentioning the drug
  n_event       reports mentioning the event
  n_total       all reports in the database

Query conventions (same as the snapshot in evaluate_pv_slm.py):
  drug  = patient.drug.openfda.generic_name
  event = patient.reaction.reactionmeddrapt.exact
Counts are reports, not patients; they are not de-duplicated and include every drug role
(suspect and concomitant). openFDA allows 240 requests/minute without an API key.

Standard library only. If openFDA cannot be reached, callers fall back to the snapshot.
"""

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, Optional

BASE = "https://api.fda.gov/drug/event.json"


def _total(search: Optional[str]) -> Dict[str, Any]:
    params = {"limit": "1"}
    if search:
        params["search"] = search
    url = BASE + "?" + urllib.parse.urlencode(params)
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                data = json.load(r)
            return {"total": data["meta"]["results"]["total"],
                    "last_updated": data["meta"].get("last_updated")}
        except urllib.error.HTTPError as e:
            if e.code == 404:  # openFDA returns 404 when nothing matches
                return {"total": 0, "last_updated": None}
            if attempt == 2:
                raise
        except urllib.error.URLError:
            if attempt == 2:
                raise
        time.sleep(1.5 * (attempt + 1))
    raise RuntimeError("unreachable")


def _drug(d: str) -> str:
    return f'patient.drug.openfda.generic_name:"{d}"'


def _event(e: str) -> str:
    return f'patient.reaction.reactionmeddrapt.exact:"{e}"'


def live_counts(drug: str, event: str) -> Dict[str, Any]:
    tot = _total(None)
    return {
        "drug": drug, "event": event,
        "n_drug_event": _total(f"{_drug(drug)}+AND+{_event(event)}".replace("+AND+", " AND "))["total"],
        "n_drug": _total(_drug(drug))["total"],
        "n_event": _total(_event(event))["total"],
        "n_total": tot["total"],
        "openfda_last_updated": tot["last_updated"],
        "retrieved_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


if __name__ == "__main__":
    import sys
    from model_architecture import disproportionality
    drug = sys.argv[1] if len(sys.argv) > 2 else "Semaglutide"
    event = sys.argv[2] if len(sys.argv) > 2 else "Nausea"
    c = live_counts(drug, event)
    print(json.dumps(c, indent=2))
    if c["n_drug_event"]:
        print(json.dumps(disproportionality(c["n_drug_event"], c["n_drug"], c["n_event"], c["n_total"]), indent=2))
