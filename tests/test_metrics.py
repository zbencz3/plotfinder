import pytest

from plotfinder.metrics import recall_at_k, reciprocal_rank, summarize


def test_recall_at_k():
    assert recall_at_k([5, 6, 7, 8, 9, 1], {1}) == 0
    assert recall_at_k([5, 1, 7], {1}) == 1
    assert recall_at_k([5, 1, 7, 8, 9, 2], {1, 2}) == 0.5
    assert recall_at_k([2, 1], {1, 2}, k=1) == 0.5


def test_reciprocal_rank():
    assert reciprocal_rank([3, 1, 2], {1}) == 0.5
    assert reciprocal_rank([3, 1, 2], {2, 1}) == 0.5  # first relevant hit counts
    assert reciprocal_rank([3], {1}) == 0


def test_summarize():
    s = summarize([([1, 2], {1}), ([2, 1], {1}), ([2], {1})])
    assert s["recall@5"] == pytest.approx(2 / 3)
    assert s["mrr"] == pytest.approx((1 + 0.5 + 0) / 3)
    assert s["n"] == 3
