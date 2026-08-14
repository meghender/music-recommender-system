"""Recommender implementations behind a single interface, so the evaluation
harness can score them all with identical code.

Every model implements `similar_items(item_idx, k) -> (indices, scores)`.
The original repo had no baseline at all, which meant there was no way to know
whether the hybrid was beating a trivial "recommend whatever is popular" rule.
It is very common for an untuned recommender to lose to that baseline.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from scipy.sparse import csr_matrix

from .fusion import fuse, mmr_rerank


class BaseRecommender(ABC):
    name: str = "base"

    @abstractmethod
    def scores(self, item_idx: int) -> np.ndarray:
        """Score vector over the whole catalogue for a given seed item."""

    def similar_items(self, item_idx: int, k: int = 10,
                      exclude: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        s = self.scores(item_idx).astype(np.float64).copy()
        s[item_idx] = -np.inf
        if exclude is not None and len(exclude):
            s[exclude] = -np.inf
        kk = min(k, np.isfinite(s).sum())
        if kk <= 0:
            return np.array([], dtype=int), np.array([])
        top = np.argpartition(-s, kk - 1)[:kk]
        top = top[np.argsort(-s[top])]
        return top, s[top]


class PopularityRecommender(BaseRecommender):
    """Non-personalised control. Returns the globally most-played tracks,
    ignoring the seed entirely."""
    name = "popularity"

    def __init__(self, user_items: csr_matrix):
        self.pop = np.asarray(user_items.sum(axis=0)).ravel().astype(np.float64)

    def scores(self, item_idx: int) -> np.ndarray:
        return self.pop


class ContentRecommender(BaseRecommender):
    """Cosine over the dense content embedding."""
    name = "content"

    def __init__(self, embeddings: np.ndarray):
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-9
        self.E = (embeddings / norms).astype(np.float32)

    def scores(self, item_idx: int) -> np.ndarray:
        return self.E @ self.E[item_idx]


class CollaborativeRecommender(BaseRecommender):
    """Cosine over learned ALS item factors."""
    name = "collaborative"

    def __init__(self, item_factors: np.ndarray):
        norms = np.linalg.norm(item_factors, axis=1, keepdims=True) + 1e-9
        self.F = (item_factors / norms).astype(np.float32)

    def scores(self, item_idx: int) -> np.ndarray:
        return self.F @ self.F[item_idx]


class CosineCollabRecommender(BaseRecommender):
    """The *original* collaborative approach — raw cosine on the playcount matrix.

    Kept deliberately so the report can quantify how much ALS actually gains.
    An ablation you can defend in an interview is worth more than a number you
    cannot explain.
    """
    name = "collab_cosine_baseline"

    def __init__(self, user_items: csr_matrix):
        X = user_items.T.tocsr().astype(np.float32)          # items x users
        norms = np.sqrt(X.multiply(X).sum(axis=1)).A.ravel() + 1e-9
        self.X = X
        self.inv_norms = (1.0 / norms).astype(np.float32)

    def scores(self, item_idx: int) -> np.ndarray:
        v = self.X[item_idx]
        return np.asarray((self.X @ v.T).todense()).ravel() * self.inv_norms * self.inv_norms[item_idx]


class HybridRecommender(BaseRecommender):
    """Content + collaborative with a principled fusion strategy and optional
    MMR diversification."""
    name = "hybrid"

    def __init__(
        self,
        content: ContentRecommender,
        collab: BaseRecommender,
        w_content: float = 0.5,
        strategy: str = "rrf",
        mmr_lambda: float | None = None,
    ):
        self.content = content
        self.collab = collab
        self.w_content = float(w_content)
        self.strategy = strategy
        self.mmr_lambda = mmr_lambda
        self.name = f"hybrid[{strategy},w={w_content:.2f}]"

    def scores(self, item_idx: int) -> np.ndarray:
        return fuse(self.content.scores(item_idx),
                    self.collab.scores(item_idx),
                    self.w_content, self.strategy)

    def similar_items(self, item_idx: int, k: int = 10,
                      exclude: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        if self.mmr_lambda is None:
            return super().similar_items(item_idx, k, exclude)
        # over-fetch, then diversify
        pool, _ = super().similar_items(item_idx, k * 5, exclude)
        s = self.scores(item_idx)
        chosen = mmr_rerank(s, self.content.E, pool, k, self.mmr_lambda)
        return chosen, s[chosen]
