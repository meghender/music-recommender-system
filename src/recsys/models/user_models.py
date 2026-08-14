"""User-level (personalised) recommenders.

MOTIVATION
----------
The original project had *no user model at all*. Despite being described as a
recommender system, it only ever answered "which songs are similar to this
song?" — an item-to-item similarity search. A user could not receive
recommendations based on their own listening history.

Offline evaluation exposed why that matters. Under an item-to-item protocol, a
trivial popularity baseline outscores every similarity model, because the
held-out track is far more likely to be globally popular than to be an
acoustic neighbour of one seed song. Item-to-item similarity is simply not the
right tool for predicting what a user will play next; it answers a different
question ("more like this"), and it should be measured on that question.

These models close the gap: they consume a user's full interaction history and
score the whole catalogue for that user, which is the task the popularity
baseline is actually competing on.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from scipy.sparse import csr_matrix

from .fusion import fuse


class BaseUserRecommender(ABC):
    name: str = "base_user"

    @abstractmethod
    def user_scores(self, user_idx: int, history: np.ndarray) -> np.ndarray:
        """Score every item for this user."""

    def recommend(self, user_idx: int, history: np.ndarray, k: int = 10
                  ) -> tuple[np.ndarray, np.ndarray]:
        s = self.user_scores(user_idx, history).astype(np.float64).copy()
        if len(history):
            s[history] = -np.inf
        kk = min(k, int(np.isfinite(s).sum()))
        if kk <= 0:
            return np.array([], dtype=int), np.array([])
        top = np.argpartition(-s, kk - 1)[:kk]
        top = top[np.argsort(-s[top])]
        return top, s[top]


class UserPopularity(BaseUserRecommender):
    """Non-personalised control: the same global top-N for everybody."""
    name = "popularity"

    def __init__(self, user_items: csr_matrix):
        self.pop = np.asarray(user_items.sum(axis=0)).ravel().astype(np.float64)

    def user_scores(self, user_idx: int, history: np.ndarray) -> np.ndarray:
        return self.pop


class UserALS(BaseUserRecommender):
    """Dot product between the learned user factor and all item factors —
    the actual ALS prediction rule."""
    name = "als"

    def __init__(self, user_factors: np.ndarray, item_factors: np.ndarray):
        self.U = user_factors.astype(np.float32)
        self.V = item_factors.astype(np.float32)

    def user_scores(self, user_idx: int, history: np.ndarray) -> np.ndarray:
        return (self.V @ self.U[user_idx]).astype(np.float64)


class UserContentProfile(BaseUserRecommender):
    """Content-based personalisation: build a taste vector as the playcount-weighted
    centroid of the user's listened tracks, then rank by cosine to it.

    This is the standard content-based user model and it is what makes the system
    able to serve a brand-new user who has listened to a handful of songs but has
    no ALS factor yet — i.e. it is the cold-start path.
    """
    name = "content_profile"

    def __init__(self, embeddings: np.ndarray, user_items: csr_matrix | None = None):
        E = embeddings.astype(np.float32)
        self.E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
        self.user_items = user_items.tocsr() if user_items is not None else None

    def profile_from_items(self, item_ids: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Build a taste vector directly from (item, weight) pairs — no stored
        per-user matrix required. This is what the deployed app uses, since it
        only ships a sampled pool of listener histories, not the full matrix."""
        if len(item_ids) == 0:
            return np.zeros(self.E.shape[1], dtype=np.float32)
        w = np.log1p(np.asarray(weights, dtype=np.float64))
        w = w if w.sum() > 0 else np.ones(len(item_ids))
        v = (self.E[item_ids] * w[:, None]).sum(axis=0)
        return v / (np.linalg.norm(v) + 1e-9)

    def profile(self, user_idx: int, history: np.ndarray) -> np.ndarray:
        if self.user_items is None:
            raise RuntimeError(
                "No stored user_items matrix — use profile_from_items(item_ids, "
                "weights) instead (this is the deploy-safe path).")
        if len(history) == 0:
            return np.zeros(self.E.shape[1], dtype=np.float32)
        w = np.asarray(self.user_items[user_idx, history].todense()).ravel()
        w = np.log1p(w) if w.sum() > 0 else np.ones(len(history))
        v = (self.E[history] * w[:, None]).sum(axis=0)
        return v / (np.linalg.norm(v) + 1e-9)

    def user_scores(self, user_idx: int, history: np.ndarray) -> np.ndarray:
        return (self.E @ self.profile(user_idx, history)).astype(np.float64)


class OnTheFlyALS(BaseUserRecommender):
    """ALS personalisation without a stored per-user factor matrix.

    `UserALS` above assumes `user_factors` for the whole user base is available
    in memory — true for local evaluation, where the full matrix is on disk
    anyway. The deployed app does not ship that matrix (see
    `recsys.config.Paths.popularity` / `demo_users` and
    `scripts/make_servepack.py` for why), so it needs a user's vector solved
    from their history at request time instead. `solve_new_user` does that in
    O(nnz_u · f²) given a precomputed `YtY` — sub-millisecond for a listener
    with a few hundred plays.
    """
    name = "als_on_the_fly"

    def __init__(self, item_factors: np.ndarray):
        from .als import precompute_YtY
        self.V = item_factors.astype(np.float32)
        self._YtY = precompute_YtY(self.V)

    def user_scores(self, user_idx: int, history: np.ndarray) -> np.ndarray:
        raise NotImplementedError(
            "OnTheFlyALS needs playcounts, not just item indices — call "
            "`score_from_history` directly.")

    def score_from_history(self, item_ids: np.ndarray, plays: np.ndarray) -> np.ndarray:
        from .als import solve_new_user
        u = solve_new_user(item_ids, plays, self.V, YtY=self._YtY)
        return (self.V @ u).astype(np.float64)

    def recommend_from_history(
        self, item_ids: np.ndarray, plays: np.ndarray, k: int = 10
    ) -> tuple[np.ndarray, np.ndarray]:
        s = self.score_from_history(item_ids, plays).copy()
        if len(item_ids):
            s[item_ids] = -np.inf
        kk = min(k, int(np.isfinite(s).sum()))
        if kk <= 0:
            return np.array([], dtype=int), np.array([])
        top = np.argpartition(-s, kk - 1)[:kk]
        top = top[np.argsort(-s[top])]
        return top, s[top]


class OnTheFlyHybrid:
    """Content + ALS personalisation, both computed from a raw (item_ids,
    plays) history — the path the deployed app actually uses, since it never
    holds a full user_factors matrix or a full interaction matrix in memory."""

    def __init__(self, als: OnTheFlyALS, content: UserContentProfile,
                w_content: float = 0.3, strategy: str = "rrf"):
        self.als, self.content = als, content
        self.w_content, self.strategy = float(w_content), strategy

    def recommend_from_history(
        self, item_ids: np.ndarray, plays: np.ndarray, k: int = 10
    ) -> tuple[np.ndarray, np.ndarray]:
        c_scores = self.content.E @ self.content.profile_from_items(item_ids, plays)
        b_scores = self.als.score_from_history(item_ids, plays)
        s = fuse(c_scores, b_scores, self.w_content, self.strategy).copy()
        if len(item_ids):
            s[item_ids] = -np.inf
        kk = min(k, int(np.isfinite(s).sum()))
        if kk <= 0:
            return np.array([], dtype=int), np.array([])
        top = np.argpartition(-s, kk - 1)[:kk]
        top = top[np.argsort(-s[top])]
        return top, s[top]


class UserHybrid(BaseUserRecommender):
    """Fuse the ALS signal with the content taste profile."""

    def __init__(self, als: UserALS, content: UserContentProfile,
                 w_content: float = 0.3, strategy: str = "rrf"):
        self.als, self.content = als, content
        self.w_content, self.strategy = float(w_content), strategy
        self.name = f"user_hybrid[{strategy},w={w_content:.2f}]"

    def user_scores(self, user_idx: int, history: np.ndarray) -> np.ndarray:
        return fuse(self.content.user_scores(user_idx, history),
                    self.als.user_scores(user_idx, history),
                    self.w_content, self.strategy)
