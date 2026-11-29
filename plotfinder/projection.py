"""3D map of the film vectors (UMAP, offline) and how faithful it is."""
import numpy as np
from sklearn.neighbors import NearestNeighbors

SEED = 42


def project(vecs: np.ndarray, dims: int = 3) -> np.ndarray:
    """UMAP on cosine distance, deterministic for a fixed seed. Returns coords scaled to [0, 1]."""
    import umap
    xyz = umap.UMAP(n_components=dims, n_neighbors=15, min_dist=0.1, metric="cosine",
                    random_state=SEED, n_jobs=1).fit_transform(vecs)
    xyz = xyz - xyz.min(axis=0)
    return (xyz / xyz.max()).astype(np.float32)  # one scale for all axes keeps the shape


def knn_preserved(high: np.ndarray, low: np.ndarray, k: int = 10, metric: str = "cosine") -> float:
    """Mean share of each point's k nearest neighbours (in `high`) that are also among its
    k nearest neighbours in `low`. 1.0 = the map keeps every neighbourhood."""
    def neighbours(x, m):
        idx = NearestNeighbors(n_neighbors=k + 1, metric=m).fit(x).kneighbors(x, return_distance=False)
        return [set(row[1:]) for row in idx]  # drop the point itself
    a, b = neighbours(high, metric), neighbours(low, "euclidean")
    return float(np.mean([len(x & y) / k for x, y in zip(a, b)]))
