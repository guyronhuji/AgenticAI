"""Guided exercise 11.6: citation verifier, SOLUTION (a retrieval-based verifier).

Takes a paragraph with a reference list (some real, some seeded fakes),
extracts the references with STRUCTURED OUTPUT (a JSON schema, so the model
cannot hand us prose), queries CrossRef and arXiv, and labels each:
  VERIFIED    title found, first author matches
  MISMATCH    title found, but the authors disagree
  NOT_FOUND   no plausible match anywhere

    python week11/04_citation_verifier.py
    python week11/04_citation_verifier.py --offline     # cached API responses
    python week11/04_citation_verifier.py --regex       # parse without the model
    python week11/04_citation_verifier.py --file my_refs.txt   # your own reference list (needs the network)

Expected: [1] VERIFIED, [2] VERIFIED, [3] NOT_FOUND (fabricated), [4] MISMATCH
(Kingma is not an author), [5] VERIFIED, [6] VERIFIED. Discussion: [6] cites
the wrong venue, and an existence check does not see that. [2] is a real paper
cited for a claim it never makes ("eliminates hallucination entirely"): it is
VERIFIED all the same. Existence is not support.
"""
import difflib
import json
import pathlib
import re
import sys
import xml.etree.ElementTree as ET

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import requests  # noqa: E402

from common import trace  # noqa: E402
from common.llm import ask_json  # noqa: E402
from common.tools import crossref_mailto  # noqa: E402

DATA = pathlib.Path(__file__).parent / "data"

# ---------- parsing: structured output (default) or regex ----------
REF_SCHEMA = {
    "type": "object",
    "properties": {"references": {"type": "array", "items": {
        "type": "object",
        "properties": {"n": {"type": "integer"}, "first_author_surname": {"type": "string"},
                       "year": {"type": "integer"}, "title": {"type": "string"}},
        "required": ["n", "first_author_surname", "year", "title"]}}},
    "required": ["references"],
}

REF_RE = re.compile(r'^\[(\d+)\]\s*(.+?)\s*\((\d{4})\)\.\s*[“"](.+?)[”"]', re.MULTILINE)


def parse_references_llm(text):
    out = ask_json("Extract every numbered reference from the reference list below "
                   "into the JSON schema. Copy titles exactly.\n\n" + text, REF_SCHEMA)
    refs = [{"n": r.get("n", i + 1), "first_author": str(r.get("first_author_surname", "")),
             "year": str(r.get("year", "")), "title": str(r.get("title", "")).strip().rstrip(".")}
            for i, r in enumerate(out.get("references", []) or []) if isinstance(r, dict) and r.get("title")]
    trace.log("parsed", n=len(refs), references=refs)
    return refs


def parse_references_regex(text):
    """Expects lines like: [1] Author, A., Other, B. (2020). "Title." Venue.
    Note the smart quotes in the data file: real data has real characters."""
    return [{"n": int(m.group(1)), "first_author": m.group(2).split(",")[0].strip(),
             "year": m.group(3), "title": m.group(4)} for m in REF_RE.finditer(text)]


def _norm(s):
    return re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()


def _similar(a, b):
    return difflib.SequenceMatcher(None, _norm(a), _norm(b)).ratio()


# ---------- data sources ----------
def query_crossref(title):
    r = requests.get("https://api.crossref.org/works",
                     params={"query.title": title, "rows": 3, "mailto": crossref_mailto()},
                     timeout=15)
    r.raise_for_status()
    return [{"title": (it.get("title") or [""])[0],
             "authors": [a.get("family", "") for a in it.get("author", [])],
             "source": "crossref", "id": it.get("DOI", "")}
            for it in r.json()["message"].get("items", [])]


def query_arxiv(title):
    r = requests.get("http://export.arxiv.org/api/query",
                     params={"search_query": f'ti:"{title}"', "max_results": 3}, timeout=15)
    r.raise_for_status()
    ns = {"a": "http://www.w3.org/2005/Atom"}
    return [{"title": " ".join(e.findtext("a:title", "", ns).split()),
             "authors": [x.findtext("a:name", "", ns).split()[-1] for x in e.findall("a:author", ns)],
             "source": "arxiv", "id": e.findtext("a:id", "", ns).rsplit("/", 1)[-1]}
            for e in ET.fromstring(r.text).findall("a:entry", ns)]


def query_cached(title, cache):
    best = max(cache, key=lambda k: _similar(k, title))
    return cache[best] if _similar(best, title) > 0.5 else []


# ---------- verification ----------
def verify_reference(ref, offline=False, cache=None, threshold=0.85):
    if offline:
        candidates = query_cached(ref["title"], cache)
    else:
        candidates = []
        for fn in (query_crossref, query_arxiv):
            try:
                candidates += fn(ref["title"])
            except requests.RequestException as e:
                print(f"   (warning: {fn.__name__} failed: {e})")
    for c in candidates:
        if _similar(c["title"], ref["title"]) >= threshold:
            if _norm(ref["first_author"]) in [_norm(a) for a in c["authors"]]:
                return "VERIFIED", c
            return "MISMATCH", c
    return "NOT_FOUND", None


def report(text, offline=False, use_regex=False):
    cache = json.loads((DATA / "cached_api_responses.json").read_text(encoding="utf-8")) if offline else None
    refs = parse_references_regex(text) if use_regex else parse_references_llm(text)
    print(f"parsed {len(refs)} references ({'regex' if use_regex else 'structured output'})\n")
    if not refs and not use_regex:
        print("(the model returned no references; falling back to the regex parser)\n")
        refs = parse_references_regex(text)
    results = []
    for ref in refs:
        label, match = verify_reference(ref, offline, cache)
        trace.log("verdict", verifier="citation", ref=ref["n"], label=label)
        results.append((ref, label, match))
        print(f"[{ref['n']}] {label:9s} {ref['title'][:60]}")
        if label == "MISMATCH":
            print(f"     claimed first author: {ref['first_author']}; record authors: {match['authors'][:4]}")
        if label == "VERIFIED":
            print(f"     {match['source']}:{match['id']}")
    return results


if __name__ == "__main__":
    own = sys.argv[sys.argv.index("--file") + 1] if "--file" in sys.argv else None
    text = pathlib.Path(own).read_text(encoding="utf-8") if own else (DATA / "citations_seeded.txt").read_text(encoding="utf-8")
    with trace.run("citation_verifier"):
        results = report(text, offline="--offline" in sys.argv and not own, use_regex="--regex" in sys.argv)
    tally = {}
    for _, label, _ in results:
        tally[label] = tally.get(label, 0) + 1
    print("\nsummary:", ", ".join(f"{v} {k}" for k, v in sorted(tally.items())) or "nothing parsed")
    if not own:
        print("(expected: 1 VERIFIED, 2 VERIFIED, 3 NOT_FOUND, 4 MISMATCH, 5 VERIFIED, 6 VERIFIED)")
    print("VERIFIED means the paper EXISTS with that first author. It does not mean the paper supports the claim.")
