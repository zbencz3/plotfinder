import os

# torch, faiss and scikit-learn each ship their own libomp on macOS. With more than one
# OpenMP thread, loading two of them in one process segfaults or deadlocks (seen with
# faiss-cpu 1.16 + torch 2.15). Must be set before any of them is imported. Embedding
# speed comes from the GPU (MPS) instead; see embed.py.
os.environ.setdefault("OMP_NUM_THREADS", "1")
