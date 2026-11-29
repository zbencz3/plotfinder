import math

import pytest

from plotfinder.bm25 import BM25
from plotfinder.text import tokenize

DOCS = [["robot", "love", "robot"], ["shark", "beach", "town", "chief"], ["robot", "war"]]


def test_idf_matches_lucene_formula():
    bm = BM25(DOCS)
    assert bm.idf("robot") == pytest.approx(math.log(1 + (3 - 2 + 0.5) / (2 + 0.5)))
    assert bm.idf("shark") == pytest.approx(math.log(1 + (3 - 1 + 0.5) / (1 + 0.5)))
    assert bm.idf("absent") == pytest.approx(math.log(1 + 3.5 / 0.5))


def test_score_by_hand():
    bm = BM25(DOCS, k1=1.2, b=0.75)
    avgdl = 9 / 3
    tf, dl = 2, 3
    expected = bm.idf("robot") * tf * 2.2 / (tf + 1.2 * (1 - 0.75 + 0.75 * dl / avgdl))
    assert bm.scores("robot")[0] == pytest.approx(expected)


def test_rare_term_outranks_common_term():
    bm = BM25(DOCS)
    assert bm.search("robot shark")[0][0] == 1


def test_tf_saturates_and_length_normalises():
    bm = BM25([["dog"] + ["cat"] * 9, ["dog"] * 10, ["cow"]], k1=1.2, b=0.75)
    one, ten = bm.scores("dog")[0], bm.scores("dog")[1]
    assert one < ten < one * 10  # more occurrences help, but sub-linearly


def test_repeated_query_terms_count_once():
    bm = BM25(DOCS)
    assert bm.scores("robot robot") == bm.scores("robot")


def test_no_match_is_empty_and_ties_break_by_id():
    bm = BM25([["dog"], ["dog"], ["cat"]])
    assert bm.search("zebra") == []
    assert [i for i, _ in bm.search("dog")] == [0, 1]


def test_tokenizer():
    assert tokenize("The Robots of Amélie's cities!") == ["robot", "amelie", "city"]
    assert tokenize("boss glass virus") == ["boss", "glass", "virus"]
