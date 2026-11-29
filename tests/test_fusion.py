import pytest

from plotfinder.fusion import rrf


def test_rrf_scores():
    fused = dict(rrf([[1, 2, 3], [3, 1]], k=60))
    assert fused[1] == pytest.approx(1 / 61 + 1 / 62)
    assert fused[3] == pytest.approx(1 / 63 + 1 / 61)
    assert fused[2] == pytest.approx(1 / 62)


def test_rrf_order_and_agreement_wins():
    assert [d for d, _ in rrf([[1, 2, 3], [3, 1]], k=60)] == [1, 3, 2]
    # a film both lists rank moderately beats one only a single list ranks first
    assert rrf([[9, 5], [8, 5]], k=1)[0][0] == 5


def test_rrf_depth_and_ties():
    assert [d for d, _ in rrf([[4, 7], [7, 4]], k=60)] == [4, 7]  # exact tie -> smaller id
    assert 7 not in dict(rrf([[1, 7]], depth=1))


def test_rrf_empty():
    assert rrf([[], []]) == []
