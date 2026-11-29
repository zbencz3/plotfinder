"""Plot cleaning and the keyword tokenizer.

The tokenizer is mirrored line for line in site/js/search.js; tests/test_parity.py and
site/tests/search.test.mjs check both against the same fixtures.
"""
import re
import unicodedata

import mwparserfromhell

# Small English stopword list. Kept short on purpose: words like "war", "love" or "time"
# carry meaning in a plot description and must stay searchable.
STOPWORDS = frozenset("""
a an and are as at be but by for from had has have he her hers him his i in into is it its
me my of on or our she that the their them then there these they this to was we were what
when where which while who whom why will with you your
""".split())

_TOKEN = re.compile(r"[a-z0-9]+")


def fold(text: str) -> str:
    """Lowercase and strip accents: 'Amélie' -> 'amelie'."""
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()


def stem(tok: str) -> str:
    """Plural stripper only (robots -> robot, cities -> city). Deliberately minimal."""
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith(("ss", "us", "is")):
        return tok[:-1]
    return tok


def tokenize(text: str) -> list[str]:
    return [stem(t) for t in _TOKEN.findall(fold(text)) if len(t) > 1 and t not in STOPWORDS]


def clean_plot(wikitext: str) -> str:
    """Plot section wikitext -> plain prose (no heading, refs, templates or files)."""
    code = mwparserfromhell.parse(wikitext)
    for tag in code.filter_tags(recursive=True):
        if str(tag.tag).lower() in ("ref", "gallery"):
            try:
                code.remove(tag)
            except ValueError:
                pass
    for h in code.filter_headings():
        code.remove(h)
    for link in code.filter_wikilinks():
        if str(link.title).lower().startswith(("file:", "image:", "category:")):
            try:
                code.remove(link)
            except ValueError:
                pass
    text = code.strip_code(normalize=True, collapse=True)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\s*\n\s*", "\n", text).strip()
    return text
