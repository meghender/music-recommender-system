"""Approximate nearest-neighbour retrieval.

The original served every request with a full `cosine_similarity(v, M)` against
the entire catalogue — O(N x D) per query, recomputed on every Streamlit rerun.
That is fine for a demo and hopeless at catalogue scale, and it is the first
thing an interviewer will probe when you say "recommender system".

HNSW (Malkov & Yashunin, 2016) builds a navigable small-world graph giving
~O(log N) query time. `benchmark()` measures the accuracy/latency trade-off so
the recall@k loss from approximation is a reported number, not an assumption.
"""
from __future__ import annotations

import time

import numpy as np

from ..config import ANN, ANNConfig

try:
    import hnswlib
    HNSW_AVAILABLE = True
except ImportError:                                    # pragma: no cover
    HNSW_AVAILABLE = False


class ANNIndex:
    """Thin wrapper with an exact fallback so the app never hard-fails."""

    def __init__(self, cfg: ANNConfig = ANN):
        self.cfg = cfg
        self.index = None
        self.embeddings: np.ndarray | None = None
        self.exact = not HNSW_AVAILABLE

    def build(self, embeddings: np.ndarray) -> ANNIndex:
        E = embeddings.astype(np.float32)
        E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
        self.embeddings = E
        if self.exact:
            return self
        n, d = E.shape
        self.index = hnswlib.Index(space=self.cfg.space, dim=d)
        self.index.init_index(max_elements=n, ef_construction=self.cfg.ef_construction,
                              M=self.cfg.M, random_seed=42)
        self.index.add_items(E, np.arange(n))
        self.index.set_ef(self.cfg.ef_search)
        return self

    def query(self, item_idx: int, k: int = 10) -> tuple[np.ndarray, np.ndarray]:
        v = self.embeddings[item_idx:item_idx + 1]
        if self.exact:
            sims = (self.embeddings @ v.T).ravel()
            top = np.argpartition(-sims, k + 1)[:k + 1]
            top = top[np.argsort(-sims[top])]
            top = top[top != item_idx][:k]
            return top, sims[top]
        labels, dists = self.index.knn_query(v, k=k + 1)
        labels, sims = labels[0], 1.0 - dists[0]
        mask = labels != item_idx
        return labels[mask][:k], sims[mask][:k]

    def benchmark(self, n_queries: int = 200, k: int = 10, seed: int = 0) -> dict:
        """Compare ANN against exact brute force on recall and latency."""
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(self.embeddings), min(n_queries, len(self.embeddings)),
                         replace=False)

        t0 = time.perf_counter()
        exact = []
        for i in idx:
            sims = self.embeddings @ self.embeddings[i]
            sims[i] = -np.inf
            top = np.argpartition(-sims, k)[:k]
            exact.append(set(top[np.argsort(-sims[top])].tolist()))
        t_exact = (time.perf_counter() - t0) / len(idx) * 1000

        t0 = time.perf_counter()
        approx = [set(self.query(int(i), k)[0].tolist()) for i in idx]
        t_ann = (time.perf_counter() - t0) / len(idx) * 1000

        recall = float(np.mean([len(a & e) / k for a, e in zip(approx, exact, strict=False)]))
        return {
            "recall_at_k_vs_exact": recall,
            "exact_latency_ms": round(t_exact, 3),
            "ann_latency_ms": round(t_ann, 3),
            "speedup": round(t_exact / t_ann, 1) if t_ann > 0 else None,
            "backend": "exact_fallback" if self.exact else "hnswlib",
        }

    def save(self, path) -> None:
        if not self.exact:
            self.index.save_index(str(path))

    def load(self, path, embeddings: np.ndarray) -> ANNIndex:
        E = embeddings.astype(np.float32)
        self.embeddings = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
        if self.exact:
            return self
        self.index = hnswlib.Index(space=self.cfg.space, dim=E.shape[1])
        self.index.load_index(str(path), max_elements=len(E))
        self.index.set_ef(self.cfg.ef_search)
        return self
