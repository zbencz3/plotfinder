import numpy as np

from plotfinder.projection import knn_preserved


def test_identical_layout_keeps_every_neighbour():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(60, 3))
    assert knn_preserved(x, x, k=5, metric="euclidean") == 1.0


def test_shuffled_layout_keeps_about_chance():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(400, 3))
    y = x[rng.permutation(400)]
    assert knn_preserved(x, y, k=10, metric="euclidean") < 0.1  # chance is 10/399


def test_two_clusters_survive_a_squash():
    rng = np.random.default_rng(2)
    hi = np.vstack([rng.normal(0, .1, (30, 10)), rng.normal(5, .1, (30, 10))])
    lo = hi[:, :2]
    assert knn_preserved(hi, lo, k=29, metric="euclidean") == 1.0  # each cluster is its own neighbourhood
