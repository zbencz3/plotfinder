"""Freeze the query sets: resolve answers to corpus ids, split dev/blind, hash the blind set.

Run once, before any retrieval run. The split is a seeded shuffle stratified by query type
(descriptive / keyword) so neither set gets all the name queries. The SHA-256 of
eval/blind.json goes into eval/blind.sha256 and both are committed before any run;
`plotfinder.evaluate` refuses to score a blind set whose hash differs.
"""
import gzip
import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVAL = ROOT / "eval"
SEED = 20261129
BLIND_SIZE = {"descriptive": 22, "keyword": 8}


def main() -> None:
    films = [json.loads(l) for l in gzip.open(ROOT / "data/raw/films.jsonl.gz", "rt", encoding="utf-8")]
    by_title = {f["title"]: f["qid"] for f in films}
    queries = json.loads((EVAL / "queries.json").read_text())
    missing = [a for q in queries for a in q["answers"] if a not in by_title]
    if missing:
        raise SystemExit(f"answers not in corpus: {missing}")
    rng = random.Random(SEED)
    dev, blind = [], []
    for qtype, n_blind in BLIND_SIZE.items():
        group = [q for q in queries if q["type"] == qtype]
        rng.shuffle(group)
        blind += group[:n_blind]
        dev += group[n_blind:]
    for name, qs in (("dev", dev), ("blind", blind)):
        out = [{"id": f"{name}-{i:02d}", **q, "answer_qids": [by_title[a] for a in q["answers"]]}
               for i, q in enumerate(qs, start=1)]
        (EVAL / f"{name}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    digest = hashlib.sha256((EVAL / "blind.json").read_bytes()).hexdigest()
    (EVAL / "blind.sha256").write_text(f"{digest}  blind.json\n")
    print(f"dev {len(dev)}, blind {len(blind)}, blind sha256 {digest}")


if __name__ == "__main__":
    main()
