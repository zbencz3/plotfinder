"""Reciprocal rank fusion. Mirrored in site/js/search.js."""


def rrf(rankings: list[list[int]], k: int = 60, depth: int = 100) -> list[tuple[int, float]]:
    """Fuse ranked id lists: score(d) = sum over lists of 1 / (k + rank), rank from 1.

    Only the top `depth` of each list counts. Ties break by smaller id so the order is
    deterministic in both Python and JS.
    """
    score: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking[:depth], start=1):
            score[doc] = score.get(doc, 0.0) + 1.0 / (k + rank)
    return sorted(score.items(), key=lambda x: (-x[1], x[0]))
