"""Passage splitting and embedding (sentence-transformers), with an on-disk cache."""
import hashlib
import re
from pathlib import Path

import numpy as np

from .config import MODELS

CACHE = Path(__file__).resolve().parent.parent / "build" / "cache"
_SENT = re.compile(r"(?<=[.!?])\s+")
_models = {}


def model(name: str):
    if name not in _models:
        import torch
        from sentence_transformers import SentenceTransformer
        # MPS output matches CPU to ~2e-7 and is ~4x faster on Apple silicon.
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        m = SentenceTransformer(MODELS[name]["st"], device=device)
        m.max_seq_length = MODELS[name]["max_tokens"]
        _models[name] = m
    return _models[name]


def passages(text: str, name: str) -> list[str]:
    """Pack whole sentences into passages that fit the model's token window."""
    m = model(name)
    budget = MODELS[name]["max_tokens"] - 2
    out, cur, cur_len = [], [], 0
    for sent in (s for para in text.split("\n") for s in _SENT.split(para) if s.strip()):
        n = len(m.tokenizer.tokenize(sent))
        if cur and cur_len + n > budget:
            out.append(" ".join(cur))
            cur, cur_len = [], 0
        cur.append(sent)
        cur_len += n
    if cur:
        out.append(" ".join(cur))
    return out


def encode(texts: list[str], name: str, batch_size: int = 64) -> np.ndarray:
    """L2-normalised float32 embeddings, cached by model + exact text list."""
    key = hashlib.sha256((name + "\x00" + "\x00".join(texts)).encode()).hexdigest()[:20]
    path = CACHE / f"{name}-{key}.npy"
    if path.exists():
        return np.load(path)
    vecs = model(name).encode(texts, batch_size=batch_size, normalize_embeddings=True,
                              show_progress_bar=len(texts) > 1000, convert_to_numpy=True).astype(np.float32)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(path, vecs)
    return vecs


def encode_queries(queries: list[str], name: str) -> np.ndarray:
    prefix = MODELS[name]["query_prefix"]
    return encode([prefix + q for q in queries], name)


def quantize(vecs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-vector symmetric int8: v ~= q / scale, scale = 127 / max|v|."""
    scale = 127.0 / np.maximum(np.abs(vecs).max(axis=1), 1e-12)
    q = np.clip(np.rint(vecs * scale[:, None]), -127, 127).astype(np.int8)
    return q, scale.astype(np.float32)


def dequantize(q: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return q.astype(np.float32) / scale[:, None]
