"""Render eval/results.json into the marked regions of site/index.html and README.md.

    python -m plotfinder.report          # rewrite the regions
    python -m plotfinder.report --check  # exit 1 if any region differs (used by the tests)

Regions look like <!-- results:table --> … <!-- /results:table --> and
<!-- num:blind_n -->30<!-- /num -->. Failure examples are picked by hand in
eval/failures.json (query id, a short line for the site, a fuller one for the README); their ranks and the films each
method returned come from results.json, so no number on the page is typed by hand.
"""
import html
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
METHODS = (("keyword", "Keyword (BM25)"), ("semantic", "Semantic (embeddings)"), ("hybrid", "Hybrid (RRF)"))
TARGETS = (ROOT / "site" / "index.html", ROOT / "README.md")


def load() -> tuple[dict, list[dict]]:
    res = json.loads((ROOT / "eval" / "results.json").read_text())
    fails = json.loads((ROOT / "eval" / "failures.json").read_text())
    return res, fails


def numbers(res: dict) -> dict[str, str]:
    n_dev, n_blind = res["dev"]["metrics"]["keyword"]["n"], res["blind"]["metrics"]["keyword"]["n"]
    return {"total_queries": str(n_dev + n_blind), "blind_n": str(n_blind), "dev_n": str(n_dev),
            "films": f"{res['films']:,}"}


def columns(res: dict) -> list[tuple[str, str, str, str]]:
    """(header, set, group, metric); group None = all queries of that set."""
    return [("Blind R@5", "blind", None, "recall@5"), ("Blind MRR", "blind", None, "mrr"),
            ("Names R@5", "blind", "keyword", "recall@5"), ("Descr. R@5", "blind", "descriptive", "recall@5"),
            ("Dev R@5", "dev", None, "recall@5"), ("Dev MRR", "dev", None, "mrr")]


def value(res, s, group, metric, method) -> float:
    block = res[s]["metrics"] if group is None else res[s]["by_type"][group]
    return block[method][metric]


def by_id(res: dict) -> dict:
    return {q["id"]: q for s in ("dev", "blind") for q in res[s]["queries"]}


def rank_text(r) -> str:
    return f"#{r}" if r else "not in top 100"


def html_table(res: dict) -> str:
    cols = columns(res)
    head = "".join(f"<th scope=col>{html.escape(c[0])}</th>" for c in cols)
    rows = []
    for m, label in METHODS:
        cells = []
        for _, s, g, metric in cols:
            v = value(res, s, g, metric, m)
            best = v == max(value(res, s, g, metric, mm) for mm, _ in METHODS)
            cells.append(f'<td{" class=best" if best else ""}>{v:.2f}<span class=cell-bar><i style="width:{v * 100:.0f}%"></i></span></td>')
        rows.append(f"<tr><th scope=row>{label}</th>{''.join(cells)}</tr>")
    nb = res["blind"]["by_type"]
    note = (f"Blind set: {res['blind']['metrics']['keyword']['n']} queries. Names: the {nb['keyword']['keyword']['n']} that name a "
            f"character or a rare word; Descr.: the {nb['descriptive']['keyword']['n']} that only describe the plot. "
            f"Dev set: {res['dev']['metrics']['keyword']['n']} queries. Best value in each column is in red.")
    return (f"<div class=table-wrap><table><caption>Blind results first; the dev set was used for tuning</caption>"
            f"<thead><tr><th scope=col>Method</th>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
            f"<p class=table-note>{note}</p>")


def md_table(res: dict) -> str:
    cols = columns(res)
    lines = ["| Method | " + " | ".join(c[0] for c in cols) + " |", "|---|" + "---:|" * len(cols)]
    for m, label in METHODS:
        cells = []
        for _, s, g, metric in cols:
            v = value(res, s, g, metric, m)
            best = v == max(value(res, s, g, metric, mm) for mm, _ in METHODS)
            cells.append(f"**{v:.2f}**" if best else f"{v:.2f}")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def html_failures(res: dict, fails: list[dict]) -> str:
    q = by_id(res)
    out = []
    for f in fails:
        r = q[f["id"]]
        ranks = f"{r['id'].split('-')[0]} query · " + " · ".join(f"{label.split()[0]} {rank_text(r['rank'][m])}" for m, label in METHODS)
        out.append(f'<div class=fail><q>{html.escape(r["query"])}</q> → {html.escape(", ".join(display(a) for a in r["answers"]))}'
                   f"<p class=ranks>{ranks}</p><p>{html.escape(f['short'])}</p></div>")
    return "".join(out)


def md_failures(res: dict, fails: list[dict]) -> str:
    q = by_id(res)
    out = []
    for f in fails:
        r = q[f["id"]]
        ranks = ", ".join(f"{label.split()[0].lower()} {rank_text(r['rank'][m])}" for m, label in METHODS)
        out.append(f"- *\"{r['query']}\"* → {', '.join(display(a) for a in r['answers'])} ({r['id'].split('-')[0]}; {ranks}). {f['why']}")
    return "\n".join(out)


def display(title: str) -> str:
    return re.sub(r" \((?:\d{4} )?(?:[\w-]+ )?film\)$", "", title)


SHAPES = {"keyword": "sq", "semantic": "ci", "hybrid": "di"}
TICKS = (1, 3, 10, 30, 100)


def rank_x(rank) -> float:
    """Horizontal position in % of the strip: log scale 1..100, misses (>100) in their own column."""
    import math
    return 95.0 if rank is None else 4.0 + 80.0 * math.log10(rank) / 2


def html_chart(res: dict) -> str:
    """Rank of the right film for each blind query where the methods disagree."""
    rows = [q for q in res["blind"]["queries"] if any(q["rank"][m] != 1 for m, _ in METHODS)]
    rows.sort(key=lambda q: (q["rank"]["hybrid"] or 999, q["rank"]["semantic"] or 999, q["rank"]["keyword"] or 999))
    n_same = len(res["blind"]["queries"]) - len(rows)
    legend = "".join(f'<span><i class="mk {SHAPES[m]} m-{m}"></i>{label.split()[0]}</span>' for m, label in METHODS)
    ticks = "".join(f'<span class=t{t} style="left:{rank_x(t):.1f}%">{t}</span>' for t in TICKS) + \
        '<span class=miss style="left:100%">missed</span>'
    band = f'<b class=top5 style="width:{rank_x(5.5):.1f}%"></b>'
    out = []
    for q in rows:
        cap = (f"\u201c{q['query']}\u201d \u2192 {display(q['answers'][0])} \u00b7 " +
               " \u00b7 ".join(f"{label.split()[0].lower()} {rank_text(q['rank'][m])}" for m, label in METHODS))
        marks = "".join(f'<i class="mk {SHAPES[m]} m-{m}" style="left:{rank_x(q["rank"][m]):.1f}%"></i>' for m, _ in METHODS)
        out.append(f'<li tabindex=0 data-cap="{html.escape(cap)}"><span class=lbl>{html.escape(display(q["answers"][0]))}</span>'
                   f'<span class=strip>{band}{marks}</span></li>')
    table = "".join(f"<tr><td>{html.escape(q['query'])}</td><td>{html.escape(display(q['answers'][0]))}</td>" +
                    "".join(f"<td>{rank_text(q['rank'][m])}</td>" for m, _ in METHODS) + "</tr>"
                    for q in res["blind"]["queries"])
    return (f'<figure class=rankviz><figcaption>Rank of the right film, by method, for the {len(rows)} blind '
            f'queries where the methods disagree. Further left is better; the shaded zone is the top five.</figcaption>'
            f'<p class=legend>{legend}</p><ol class=rows>{"".join(out)}</ol>'
            f'<p class=axis><span class=lbl></span><span class=ticks>{ticks}</span></p>'
            f'<p class=same>The other {n_same} blind queries: all three methods rank the right film first.</p>'
            f'<p id=viz-cap class=viz-cap aria-live=polite>Tap or hover a row to see the query.</p>'
            f'<details><summary>Show as a table</summary><div class=table-wrap><table class=ranks-table><thead><tr>'
            f'<th scope=col>Blind query</th><th scope=col>Film</th>'
            + "".join(f"<th scope=col>{label.split()[0]}</th>" for _, label in METHODS) +
            f'</tr></thead><tbody>{table}</tbody></table></div></details></figure>')


def md_parity() -> str:
    path = ROOT / "eval" / "parity.json"
    if not path.exists():
        return "(run `make parity`)"
    par = json.loads(path.read_text())["blind"]
    cells = "; ".join(f"{label.split()[0].lower()} {par[m]['recall@5']:.2f} / {par[m]['mrr']:.2f} "
                      f"(reported {par[m]['python_recall5']:.2f} / {par[m]['python_mrr']:.2f})" for m, label in METHODS)
    same = ", ".join(f"{label.split()[0].lower()} {par[m]['identical_top5']}" for m, label in METHODS)
    text = (f"In the browser, with the int8 model the page actually loads, blind recall@5 / MRR are: {cells}. "
            f"Identical top-5 lists to the Python run: {same}.")
    fp32_path = ROOT / "eval" / "parity_fp32.json"
    if fp32_path.exists():
        fp = json.loads(fp32_path.read_text())["blind"]
        fp_same = ", ".join(f"{label.split()[0].lower()} {fp[m]['identical_top5']}" for m, label in METHODS)
        text += f" With the full-precision ONNX model in the same JavaScript: {fp_same}"
        if all(len(set(fp[m]["identical_top5"].split("/"))) == 1 for m, _ in METHODS):
            text += ", so the gap comes from quantizing the model, not from the JavaScript port"
        text += " ([eval/parity_fp32.json](eval/parity_fp32.json))."
    return text


def render(text: str, res: dict, fails: list[dict], markdown: bool) -> str:
    blocks = {"parity": md_parity() if markdown else "", "chart": "" if markdown else html_chart(res),"table": md_table(res) if markdown else html_table(res),
              "failures": md_failures(res, fails) if markdown else html_failures(res, fails)}
    for name, body in blocks.items():
        if not body:
            continue
        text = re.sub(rf"(<!-- results:{name} -->)(.*?)(<!-- /results:{name} -->)",
                      lambda m: f"{m[1]}\n{body}\n{m[3]}", text, flags=re.S)
    for name, val in numbers(res).items():
        text = re.sub(rf"(<!-- num:{name} -->)(.*?)(<!-- /num -->)", lambda m: f"{m[1]}{val}{m[3]}", text)
    return text


def main() -> None:
    res, fails = load()
    stale = []
    for path in TARGETS:
        old = path.read_text()
        new = render(old, res, fails, markdown=path.suffix == ".md")
        if new != old:
            stale.append(path.name)
            if "--check" not in sys.argv:
                path.write_text(new)
    if "--check" in sys.argv and stale:
        raise SystemExit(f"out of date with eval/results.json: {', '.join(stale)}; run python -m plotfinder.report")
    print("stale:" if "--check" in sys.argv else "updated:", stale or "none")


if __name__ == "__main__":
    main()
