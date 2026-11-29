"""One command, raw snapshot -> everything the site and the evaluation need.

    python -m plotfinder.build

Writes site/data/ (shipped) and build/ (offline only: faiss.index, corpus_qids.json for scripts/parity.mjs):
  meta.json      titles, years, Wikipedia links, snippets
  vectors.bin    int8 passage vectors | float32 per-vector scales | uint16 owning film
  bm25.bin       uint16 doc lengths, then per term: varint df, df x (varint doc gap, varint tf)
  terms.txt      the BM25 vocabulary, one term per line, same order as bm25.bin
  manifest.json  model, parameters, byte offsets and sizes; the site reads its settings here
"""
import json
import re
from pathlib import Path

import faiss

from . import config
from .corpus import load
from .retrieval import Retriever

ROOT = Path(__file__).resolve().parent.parent
SITE_DATA = ROOT / "site" / "data"
BUILD = ROOT / "build"


def varint(n: int, out: bytearray) -> None:
    while n >= 0x80:
        out.append((n & 0x7F) | 0x80)
        n >>= 7
    out.append(n)


def display_title(title: str) -> str:
    return re.sub(r" \((?:\d{4} )?(?:[\w-]+ )?film\)$", "", title)


def snippet(plot: str, n: int = config.SNIPPET_CHARS) -> str:
    flat = " ".join(plot.split())
    return flat if len(flat) <= n else flat[:n].rsplit(" ", 1)[0] + "…"


def export_bm25(ret: Retriever) -> dict:
    bm = ret.bm25
    terms = sorted(bm.postings)
    out = bytearray()
    for dl in bm.doc_len:
        out += min(dl, 65535).to_bytes(2, "little")
    for t in terms:
        plist = bm.postings[t]
        varint(len(plist), out)
        prev = 0
        for doc, tf in plist:
            varint(doc - prev, out)
            varint(tf, out)
            prev = doc
    (SITE_DATA / "bm25.bin").write_bytes(bytes(out))
    (SITE_DATA / "terms.txt").write_text("\n".join(terms), encoding="utf-8")
    return {"terms": len(terms), "postings": sum(len(p) for p in bm.postings.values()),
            "avgdl": bm.avgdl, "k1": bm.k1, "b": bm.b}


def export_vectors(ret: Retriever) -> dict:
    n, dim = ret.q8.shape
    blob = ret.q8.tobytes() + ret.scale.tobytes() + ret.owner.astype("<u2").tobytes()
    (SITE_DATA / "vectors.bin").write_bytes(blob)
    return {"count": n, "dim": dim, "scales_offset": n * dim, "owner_offset": n * dim + 4 * n}


def main() -> None:
    films = load()
    SITE_DATA.mkdir(parents=True, exist_ok=True)
    BUILD.mkdir(exist_ok=True)
    ret = Retriever(films)
    faiss.write_index(ret.index, str(BUILD / "faiss.index"))
    (BUILD / "corpus_qids.json").write_text(json.dumps([f["qid"] for f in films]))
    meta = [{"t": display_title(f["title"]), "y": f["year"], "w": f["title"].replace(" ", "_"),
             "s": snippet(f["plot"])} for f in films]
    (SITE_DATA / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    m = config.MODELS[config.MODEL]
    manifest = {
        "films": len(films),
        "model": {"name": config.MODEL, "js": m["js"], "pooling": m["pooling"], "query_prefix": m["query_prefix"]},
        "chunking": config.CHUNKING,
        "vectors": export_vectors(ret),
        "bm25": export_bm25(ret),
        "rrf": {"k": config.RRF_K, "depth": config.RRF_DEPTH},
    }
    manifest["bytes"] = {p.name: p.stat().st_size for p in sorted(SITE_DATA.iterdir()) if p.name != "manifest.json"}
    (SITE_DATA / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps(manifest["bytes"]), f"{len(ret.owner)} vectors")


if __name__ == "__main__":
    main()
