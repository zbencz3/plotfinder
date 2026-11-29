"""The three retrievers over one corpus: keyword (BM25), semantic (FAISS) and hybrid (RRF)."""
import faiss
import numpy as np

from . import config
from .bm25 import BM25
from .embed import dequantize, encode, encode_queries, passages, quantize
from .fusion import rrf
from .text import tokenize


def film_vectors(films: list[dict], model: str, chunking: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """int8 vectors, their per-vector scales, and for each vector the film it belongs to."""
    chunks = [passages(f["plot"], model) for f in films]
    if chunking == "first":
        texts, owner = [c[0] for c in chunks], np.arange(len(films))
        vecs = encode(texts, model)
    else:
        texts = [p for c in chunks for p in c]
        owner = np.repeat(np.arange(len(films)), [len(c) for c in chunks])
        vecs = encode(texts, model)
        if chunking == "mean":
            summed = np.zeros((len(films), vecs.shape[1]), np.float32)
            np.add.at(summed, owner, vecs)
            vecs = summed / np.linalg.norm(summed, axis=1, keepdims=True)
            owner = np.arange(len(films))
    q, scale = quantize(vecs)
    return q, scale, owner.astype(np.int32)


class Retriever:
    def __init__(self, films: list[dict], model: str = config.MODEL, chunking: str = config.CHUNKING,
                 k1: float = config.BM25_K1, b: float = config.BM25_B,
                 rrf_k: int = config.RRF_K, rrf_depth: int = config.RRF_DEPTH):
        self.films, self.model = films, model
        self.rrf_k, self.rrf_depth = rrf_k, rrf_depth
        self.bm25 = BM25([tokenize(f["plot"]) for f in films], k1=k1, b=b)
        self.q8, self.scale, self.owner = film_vectors(films, model, chunking)
        self.index = faiss.IndexFlatIP(self.q8.shape[1])
        self.index.add(dequantize(self.q8, self.scale))

    def keyword(self, query: str, k: int = 100) -> list[int]:
        return [i for i, _ in self.bm25.search(query, k)]

    def semantic_many(self, queries: list[str], k: int = 100) -> list[list[int]]:
        qv = encode_queries(queries, self.model)
        _, idx = self.index.search(qv, min(len(self.owner), k * 8))
        out = []
        for row in idx:
            seen: dict[int, None] = {}
            for j in row:  # rows are sorted by score, so the first hit per film is its best passage
                seen.setdefault(int(self.owner[j]), None)
                if len(seen) == k:
                    break
            out.append(list(seen))
        return out

    def run(self, queries: list[str], k: int = 100) -> dict[str, list[list[int]]]:
        kw = [self.keyword(q, k) for q in queries]
        sem = self.semantic_many(queries, k)
        hyb = [[d for d, _ in rrf([a, b], k=self.rrf_k, depth=self.rrf_depth)][:k] for a, b in zip(kw, sem)]
        return {"keyword": kw, "semantic": sem, "hybrid": hyb}
