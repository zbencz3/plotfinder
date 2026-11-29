"""Evaluation: recall@5 and MRR for keyword, semantic and hybrid retrieval.

    python -m plotfinder.evaluate dev      # score the dev set with the current config
    python -m plotfinder.evaluate tune     # grid over the tunables, dev set only -> eval/tuning.json
    python -m plotfinder.evaluate final    # the ONE blind run: dev + blind -> eval/results.json

`final` checks eval/blind.json against the hash committed in eval/blind.sha256 and refuses
to run if eval/results.json already holds a blind result.
"""
import hashlib
import itertools
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from . import config
from .corpus import load
from .metrics import reciprocal_rank, summarize
from .retrieval import Retriever

ROOT = Path(__file__).resolve().parent.parent
EVAL = ROOT / "eval"
METHODS = ("keyword", "semantic", "hybrid")


def load_set(name: str) -> list[dict]:
    if name == "blind":
        want = (EVAL / "blind.sha256").read_text().split()[0]
        got = hashlib.sha256((EVAL / "blind.json").read_bytes()).hexdigest()
        if got != want:
            raise SystemExit(f"blind.json hash {got} != committed {want}")
    return json.loads((EVAL / f"{name}.json").read_text())


def score(ret: Retriever, queries: list[dict]) -> dict:
    qid_to_doc = {f["qid"]: i for i, f in enumerate(ret.films)}
    runs = ret.run([q["query"] for q in queries])
    rel = [{qid_to_doc[a] for a in q["answer_qids"]} for q in queries]
    out = {"metrics": {}, "by_type": {}, "queries": []}
    for m in METHODS:
        out["metrics"][m] = summarize(list(zip(runs[m], rel)))
        for t in sorted({q["type"] for q in queries}):
            sel = [(r, s) for r, s, q in zip(runs[m], rel, queries) if q["type"] == t]
            out["by_type"].setdefault(t, {})[m] = summarize(sel)
    for i, q in enumerate(queries):
        row = {"id": q["id"], "type": q["type"], "query": q["query"], "answers": q["answers"], "rank": {}, "top5": {}}
        for m in METHODS:
            rr = reciprocal_rank(runs[m][i], rel[i])
            row["rank"][m] = round(1 / rr) if rr else None
            row["top5"][m] = [ret.films[d]["title"] for d in runs[m][i][:5]]
        out["queries"].append(row)
    return out


def table(name: str, res: dict) -> str:
    lines = [f"{name:6} {'method':9} {'recall@5':>9} {'MRR':>6}   " + "   ".join(res["by_type"])]
    for m in METHODS:
        mt = res["metrics"][m]
        bt = "   ".join(f"{t[:4]} R@5 {v[m]['recall@5']:.2f}" for t, v in res["by_type"].items())
        lines.append(f"{'':6} {m:9} {mt['recall@5']:9.3f} {mt['mrr']:6.3f}   {bt}")
    return "\n".join(lines)


def current_config() -> dict:
    return {k: getattr(config, k) for k in ("MODEL", "CHUNKING", "BM25_K1", "BM25_B", "RRF_K", "RRF_DEPTH")}


def tune() -> None:
    films, dev = load(), load_set("dev")
    log = []
    for model, chunking in itertools.product(config.MODELS, ("first", "passages", "mean")):
        ret = Retriever(films, model=model, chunking=chunking)
        res = score(ret, dev)
        log.append({"model": model, "chunking": chunking, "vectors": len(ret.owner),
                    **{f"{m}_{k}": round(res["metrics"][m][k], 4) for m in METHODS for k in ("recall@5", "mrr")}})
        print(model, chunking, len(ret.owner), table("dev", res), sep="\n", flush=True)
        if (model, chunking) == (config.MODEL, config.CHUNKING):
            best = ret
    for k1, b in itertools.product((0.9, 1.2, 1.5), (0.5, 0.75, 0.9)):
        best.bm25.k1, best.bm25.b = k1, b
        res = score(best, dev)
        log.append({"bm25_k1": k1, "bm25_b": b, **{f"keyword_{k}": round(res["metrics"]["keyword"][k], 4)
                                                  for k in ("recall@5", "mrr")}})
    best.bm25.k1, best.bm25.b = config.BM25_K1, config.BM25_B
    for rrf_k in (10, 30, 60, 100):
        best.rrf_k = rrf_k
        res = score(best, dev)
        log.append({"rrf_k": rrf_k, **{f"hybrid_{k}": round(res["metrics"]["hybrid"][k], 4) for k in ("recall@5", "mrr")}})
    (EVAL / "tuning.json").write_text(json.dumps(log, indent=1) + "\n")
    for row in log[len(config.MODELS) * 3:]:
        print(row)


def final() -> None:
    out_path = EVAL / "results.json"
    if out_path.exists() and "blind" in json.loads(out_path.read_text()):
        raise SystemExit("eval/results.json already has a blind result; the blind set is run once.")
    films = load()
    ret = Retriever(films)
    res = {"generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "config": current_config(), "films": len(films), "vectors": len(ret.owner),
           "blind_sha256": (EVAL / "blind.sha256").read_text().split()[0]}
    for name in ("dev", "blind"):
        res[name] = score(ret, load_set(name))
        print(table(name, res[name]))
    out_path.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "dev"
    if cmd == "tune":
        tune()
    elif cmd == "final":
        final()
    elif cmd == "dev":
        res = score(Retriever(load()), load_set("dev"))
        print(table("dev", res))
        for q in res["queries"]:
            print(q["id"], q["type"][:4], q["rank"], q["query"][:60])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
