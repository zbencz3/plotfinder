"""Retrieval metrics over ranked id lists."""


def recall_at_k(ranked: list[int], relevant: set[int], k: int = 5) -> float:
    """Share of the relevant films that appear in the top k."""
    return len(set(ranked[:k]) & relevant) / len(relevant)


def reciprocal_rank(ranked: list[int], relevant: set[int]) -> float:
    """1 / rank of the first relevant film; 0 if none is ranked."""
    for i, doc in enumerate(ranked, start=1):
        if doc in relevant:
            return 1.0 / i
    return 0.0


def summarize(runs: list[tuple[list[int], set[int]]], k: int = 5) -> dict[str, float]:
    n = len(runs)
    return {"recall@5" if k == 5 else f"recall@{k}": sum(recall_at_k(r, rel, k) for r, rel in runs) / n,
            "mrr": sum(reciprocal_rank(r, rel) for r, rel in runs) / n,
            "n": n}
