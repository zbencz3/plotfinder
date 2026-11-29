"""Load the raw snapshot into cleaned film records."""
import gzip
import json
from functools import lru_cache
from pathlib import Path

from .text import clean_plot

RAW = Path(__file__).resolve().parent.parent / "data" / "raw" / "films.jsonl.gz"


@lru_cache(maxsize=1)
def load() -> list[dict]:
    films = []
    with gzip.open(RAW, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            films.append({"qid": r["qid"], "title": r["title"], "year": r["year"],
                          "revid": r["revid"], "sitelinks": r["sitelinks"], "plot": clean_plot(r["plot_wikitext"])})
    return films
