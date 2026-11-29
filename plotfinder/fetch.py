"""Fetch the raw corpus: well-known films and their English Wikipedia plot sections.

"Well-known" = most Wikipedia language editions (Wikidata sitelinks). "Film" (Q11424),
"animated feature film" (Q202866), "anime film" (Q20650540) and "film remake" (Q1257444)
all count: Wikidata types many Pixar, Ghibli and remake titles only as one of the latter. For each film we
store the Plot section's raw wikitext and the revision id it came from, so the snapshot
in data/raw/films.jsonl.gz is reproducible and attributable. This is the only step that
touches the network; `python -m plotfinder.build` works offline from the snapshot.

    python -m plotfinder.fetch            # writes data/raw/films.jsonl.gz
"""
import gzip
import json
import re
import sys
import time
from pathlib import Path

import mwparserfromhell
import requests

UA = {"User-Agent": "plotfinder-build/0.1 (offline dataset script; python-requests)"}
OUT = Path(__file__).resolve().parent.parent / "data" / "raw" / "films.jsonl.gz"
TARGET = 5000
CANDIDATES = 6500
MIN_PLOT_WORDS = 120
PLOT_HEADING = re.compile(r"^\s*(plot|plot summary|synopsis|story|storyline|summary)\s*$", re.I)

SPARQL = """
SELECT ?film ?article (MAX(?l) AS ?links) (MIN(YEAR(?date)) AS ?year) WHERE {
  VALUES ?type { wd:Q11424 wd:Q202866 wd:Q20650540 wd:Q1257444 }
  ?film wdt:P31 ?type; wikibase:sitelinks ?l.
  FILTER(?l >= 20)
  ?article schema:about ?film; schema:isPartOf <https://en.wikipedia.org/>.
  OPTIONAL { ?film wdt:P577 ?date. }
} GROUP BY ?film ?article ORDER BY DESC(?links) LIMIT %d
"""


def candidates(n: int) -> list[dict]:
    r = requests.get("https://query.wikidata.org/sparql", headers={**UA, "Accept": "application/sparql-results+json"},
                     params={"query": SPARQL % n}, timeout=300)
    r.raise_for_status()
    out = []
    for b in r.json()["results"]["bindings"]:
        title = requests.utils.unquote(b["article"]["value"].rsplit("/wiki/", 1)[1]).replace("_", " ")
        out.append({"qid": b["film"]["value"].rsplit("/", 1)[1], "title": title,
                    "sitelinks": int(b["links"]["value"]),
                    "year": int(b["year"]["value"]) if "year" in b else None})
    return out


def plot_section(wikitext: str) -> str | None:
    code = mwparserfromhell.parse(wikitext)
    for sec in code.get_sections(levels=[2]):
        heading = sec.filter_headings()[0].title.strip_code()
        if PLOT_HEADING.match(heading):
            return str(sec)
    return None


def get(url: str, params: dict, tries: int = 8) -> requests.Response:
    """GET with backoff on 429/5xx, honouring Retry-After."""
    for attempt in range(tries):
        r = requests.get(url, headers=UA, params=params, timeout=120)
        if r.status_code != 429 and r.status_code < 500:
            r.raise_for_status()
            return r
        wait = int(r.headers.get("Retry-After", 0)) or 5 * 2 ** attempt
        print(f"  HTTP {r.status_code}, waiting {wait}s", file=sys.stderr)
        time.sleep(wait)
    r.raise_for_status()
    return r


def fetch_wikitext(titles: list[str]) -> dict[str, tuple[int, str]]:
    r = get("https://en.wikipedia.org/w/api.php", {
        "action": "query", "format": "json", "formatversion": 2, "redirects": 1,
        "prop": "revisions", "rvprop": "ids|content", "rvslots": "main", "titles": "|".join(titles)})
    data = r.json()["query"]
    back = {}  # resolved title -> requested title
    for m in data.get("normalized", []) + data.get("redirects", []):
        back[m["to"]] = back.get(m["from"], m["from"])
    out = {}
    for p in data["pages"]:
        if "revisions" not in p:
            continue
        rev = p["revisions"][0]
        out[back.get(p["title"], p["title"])] = (rev["revid"], rev["slots"]["main"]["content"])
    return out


def main() -> None:
    cands = candidates(CANDIDATES)
    print(f"{len(cands)} candidate films from Wikidata", file=sys.stderr)
    films = []
    for i in range(0, len(cands), 50):
        batch = cands[i:i + 50]
        texts = fetch_wikitext([c["title"] for c in batch])
        for c in batch:
            if c["title"] not in texts:
                continue
            revid, wt = texts[c["title"]]
            plot = plot_section(wt)
            if plot and len(mwparserfromhell.parse(plot).strip_code().split()) >= MIN_PLOT_WORDS:
                films.append({**c, "revid": revid, "plot_wikitext": plot})
        print(f"  {i + len(batch)}/{len(cands)} fetched, {len(films)} with a plot", file=sys.stderr)
        if len(films) >= TARGET:
            break
        time.sleep(1.5)
    films = films[:TARGET]
    with gzip.open(OUT, "wt", encoding="utf-8") as f:
        for film in films:
            f.write(json.dumps(film, ensure_ascii=False) + "\n")
    print(f"wrote {len(films)} films to {OUT}", file=sys.stderr)


if __name__ == "__main__":
    main()
