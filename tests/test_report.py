"""The README and the site must show exactly the numbers in eval/results.json."""
import json
import re
from pathlib import Path

import pytest

from plotfinder import report

ROOT = Path(__file__).resolve().parent.parent
HAS_RESULTS = (ROOT / "eval" / "results.json").exists()


@pytest.mark.skipif(not HAS_RESULTS, reason="no blind run yet")
@pytest.mark.parametrize("path", report.TARGETS, ids=lambda p: p.name)
def test_page_matches_results_file(path):
    res, fails = report.load()
    text = path.read_text()
    assert report.render(text, res, fails, markdown=path.suffix == ".md") == text, \
        f"{path.name} is stale; run `make report`"


@pytest.mark.skipif(not HAS_RESULTS, reason="no blind run yet")
def test_every_blind_metric_appears_on_both_pages():
    res = json.loads((ROOT / "eval" / "results.json").read_text())
    for path in report.TARGETS:
        text = path.read_text()
        for m in ("keyword", "semantic", "hybrid"):
            for k in ("recall@5", "mrr"):
                assert f"{res['blind']['metrics'][m][k]:.2f}" in text, (path.name, m, k)


def test_render_fills_regions():
    res = {"films": 5000,
           "dev": {"metrics": {m: {"recall@5": .5, "mrr": .4, "n": 2} for m in ("keyword", "semantic", "hybrid")},
                   "by_type": {}, "queries": []},
           "blind": {"metrics": {m: {"recall@5": .25, "mrr": .125, "n": 4} for m in ("keyword", "semantic", "hybrid")},
                     "by_type": {t: {m: {"recall@5": .5, "mrr": .5, "n": 2} for m in ("keyword", "semantic", "hybrid")}
                                 for t in ("keyword", "descriptive")},
                     "queries": [{"id": "blind-01", "query": "q", "answers": ["Jaws (film)"],
                                  "rank": {"keyword": 1, "semantic": None, "hybrid": 3}}]}}
    fails = [{"id": "blind-01", "why": "because"}]
    out = report.render("<!-- num:blind_n -->x<!-- /num --> <!-- results:failures -->old<!-- /results:failures -->",
                        res, fails, markdown=True)
    assert "<!-- num:blind_n -->4<!-- /num -->" in out
    assert "Jaws (blind; keyword #1, semantic not in top 100, hybrid #3). because" in out
    assert "old" not in out
    assert re.search(r"\| Keyword \(BM25\) \| \*\*0\.25\*\*", report.render("<!-- results:table --><!-- /results:table -->", res, fails, True))


def test_chart_scale_and_rows():
    assert report.rank_x(1) == 4.0
    assert report.rank_x(100) == 84.0
    assert report.rank_x(10) == 44.0
    assert report.rank_x(None) > report.rank_x(100)  # a miss sits right of every rank
    q = lambda i, r: {"id": f"blind-{i}", "query": f"q{i}", "answers": ["Jaws (film)"],
                      "rank": {"keyword": r[0], "semantic": r[1], "hybrid": r[2]}}
    res = {"blind": {"queries": [q(1, (1, 1, 1)), q(2, (1, None, 3)), q(3, (2, 1, 1))]}}
    out = report.html_chart(res)
    assert out.count("<li tabindex=0") == 2          # only queries where the methods disagree
    assert "The other 1 blind queries" in out
    assert out.index("q3") < out.index("q2")          # sorted by hybrid rank
    assert "semantic not in top 100" in out
