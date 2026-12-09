"""Guided exercise 11.6: citation verifier. Fill in the TODOs.

Milestones:
  M1  references parsed to structured records (print them)
  M2  one API queried (CrossRef first: keyless JSON; open the URL in a browser
      and find the title and author fields by eye)
  M3  all labels produced (VERIFIED / MISMATCH / NOT_FOUND)
  M4  a readable report with the mismatch evidence shown
Run offline with cached API responses if the network is flaky:
    python week11/04_citation_verifier_skeleton.py --offline
When M4 works, try your own reference list (needs the network):
    python week11/04_citation_verifier_skeleton.py --file my_refs.txt
"""
import difflib
import json
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import requests  # noqa: E402

from common.llm import ask_json  # noqa: E402
from common.tools import crossref_mailto  # noqa: E402

DATA = pathlib.Path(__file__).parent / "data"

# TODO 1: a JSON schema for {"references": [{n, first_author_surname, year, title}, ...]}
REF_SCHEMA = {"type": "object", "properties": {}, "required": []}


def parse_references(text):
    """Structured output: the model fills the schema; you get dicts, not prose."""
    out = ask_json("Extract every numbered reference from the reference list below "
                   "into the JSON schema. Copy titles exactly.\n\n" + text, REF_SCHEMA)
    # TODO 2: convert out["references"] into dicts with keys n, first_author, year, title
    return []


def _norm(s):
    return re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()


def _similar(a, b):
    return difflib.SequenceMatcher(None, _norm(a), _norm(b)).ratio()


def query_crossref(title):
    """Return a list of {"title": str, "authors": [surnames]} candidates."""
    r = requests.get("https://api.crossref.org/works",
                     params={"query.title": title, "rows": 3, "mailto": crossref_mailto()},
                     timeout=15)
    r.raise_for_status()
    items = r.json()["message"].get("items", [])
    # TODO 3: build the candidate list from items (title is a list; authors have "family")
    return []


def query_cached(title, cache):
    best = max(cache, key=lambda k: _similar(k, title))
    return cache[best] if _similar(best, title) > 0.5 else []


def verify_reference(ref, offline=False, cache=None, threshold=0.85):
    candidates = query_cached(ref["title"], cache) if offline else query_crossref(ref["title"])
    # TODO 4: for each candidate with title similarity >= threshold:
    #   first author surname in the record's authors -> "VERIFIED", candidate
    #   otherwise                                     -> "MISMATCH", candidate
    # no candidate above threshold                    -> "NOT_FOUND", None
    # Then think: what happens at threshold 0.6? at 0.98?
    return "NOT_FOUND", None


if __name__ == "__main__":
    offline = "--offline" in sys.argv
    cache = json.loads((DATA / "cached_api_responses.json").read_text(encoding="utf-8")) if offline else None
    own = sys.argv[sys.argv.index("--file") + 1] if "--file" in sys.argv else None
    if own:
        offline, cache = False, None
    text = pathlib.Path(own).read_text(encoding="utf-8") if own else (DATA / "citations_seeded.txt").read_text(encoding="utf-8")
    refs = parse_references(text)
    print(f"parsed {len(refs)} references")
    for ref in refs:
        label, match = verify_reference(ref, offline, cache)
        print(f"[{ref['n']}] {label:9s} {ref['title'][:60]}")
        # TODO 5: on MISMATCH print claimed vs record authors
    if not own:
        print("\n(expected: 1 VERIFIED, 2 VERIFIED, 3 NOT_FOUND, 4 MISMATCH, 5 VERIFIED, 6 VERIFIED)")
