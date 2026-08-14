"""Implicit-feedback Alternating Least Squares, implemented from scratch.

This replaces the original collaborative tower, which was a raw cosine similarity
over the user x item playcount matrix. That approach has three problems:

1. **No learning.** Cosine over co-occurrence counts has no parameters and cannot
   generalise beyond observed co-listens. Two tracks with disjoint listener sets
   get similarity exactly 0 even when both sit in the same taste cluster.
2. **Popularity bias.** Raw playcounts mean a handful of heavy-rotation tracks
   dominate every neighbourhood.
3. **Power users.** A user with 900 plays contributes ~30x the signal of a user
   with 30 plays, purely as an artefact of the magnitude, not of preference.

ALS with confidence weighting (Hu, Koren & Volinsky, ICDM 2008) addresses all
three. We minimise

    L = sum_{u,i} c_ui (p_ui - x_u^T y_i)^2 + lambda (||X||^2 + ||Y||^2)

with p_ui = 1[r_ui > 0] and c_ui = 1 + alpha * r_ui. The key trick that makes
this tractable is that the sum over *all* items factorises:

    sum_i c_ui y_i y_i^T = Y^T Y + Y_u^T (C_u - I) Y_u

so the O(n_items) term Y^T Y is computed once per iteration and only the user's
observed items contribute to the correction. Each solve is then O(nnz_u * f^2).
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix

from ..config import ALS, ALSConfig


def bm25_weight(X: csr_matrix, k1: float = 100.0, b: float = 0.8) -> csr_matrix:
    """BM25 re-weighting of an implicit user x item matrix.

    Down-weights globally popular items (the IDF term) and normalises for user
    activity level (the length term). Standard preprocessing for implicit ALS and
    worth roughly +15-25% NDCG over raw counts in most benchmarks.
    """
    X = X.tocsc().astype(np.float64)
    n_users = X.shape[0]

    # IDF over item document frequency.
    # NOTE: X is CSC here, so `X.indices` holds ROW indices — using bincount on it
    # would count users, not items. Column non-zero counts come from indptr.
    df = np.diff(X.indptr)
    # Clamp: items observed for nearly every user would otherwise get a negative
    # IDF, which flips the sign of the ALS confidence term.
    idf = np.maximum(np.log(n_users / (1.0 + df)), 1e-3)

    # user "document length" normalisation
    row_sums = np.asarray(X.sum(axis=1)).ravel()
    avg_len = row_sums.mean() if row_sums.mean() > 0 else 1.0
    length_norm = (1.0 - b) + b * row_sums / avg_len

    for i in range(X.shape[1]):
        lo, hi = X.indptr[i], X.indptr[i + 1]
        if lo == hi:
            continue
        rows = X.indices[lo:hi]
        vals = X.data[lo:hi]
        X.data[lo:hi] = (idf[i] * (k1 + 1.0) * vals /
                         (k1 * length_norm[rows] + vals))
    return X.tocsr().astype(np.float32)


class ALSModel:
    """Implicit ALS. `fit` learns user and item factors; item factors double as
    item embeddings for the collaborative retrieval tower."""

    def __init__(self, cfg: ALSConfig = ALS):
        self.cfg = cfg
        self.user_factors: np.ndarray | None = None
        self.item_factors: np.ndarray | None = None
        self.loss_history: list[float] = []

    # ---------------- internals ----------------
    @staticmethod
    def _solve_side(
        Cui: csr_matrix, X: np.ndarray, Y: np.ndarray, reg: float, alpha: float
    ) -> np.ndarray:
        """Update X (one row per entity in Cui) holding Y fixed."""
        f = Y.shape[1]
        YtY = Y.T @ Y + reg * np.eye(f, dtype=np.float64)
        X_new = np.zeros_like(X, dtype=np.float64)

        indptr, indices, data = Cui.indptr, Cui.indices, Cui.data
        for u in range(Cui.shape[0]):
            lo, hi = indptr[u], indptr[u + 1]
            if lo == hi:
                continue
            idx = indices[lo:hi]
            conf = 1.0 + alpha * data[lo:hi]          # c_ui
            Yu = Y[idx]                                # (nnz, f)

            # A = YtY + Yu^T (C_u - I) Yu ; b = Yu^T C_u p_u  with p_u = 1
            A = YtY + Yu.T @ (Yu * (conf - 1.0)[:, None])
            b = Yu.T @ conf
            X_new[u] = np.linalg.solve(A, b)
        return X_new

    def _loss(self, Cui: csr_matrix) -> float:
        """Regularised objective, computed with the same factorisation trick so it
        stays O(nnz) rather than O(n_users * n_items)."""
        X, Y = self.user_factors.astype(np.float64), self.item_factors.astype(np.float64)
        alpha, reg = self.cfg.alpha, self.cfg.regularization
        YtY = Y.T @ Y

        # baseline term: all pairs contribute (0 - x_u^T y_i)^2 with c=1
        loss = float(np.einsum("uf,fg,ug->", X, YtY, X))

        indptr, indices, data = Cui.indptr, Cui.indices, Cui.data
        for u in range(Cui.shape[0]):
            lo, hi = indptr[u], indptr[u + 1]
            if lo == hi:
                continue
            idx, conf = indices[lo:hi], 1.0 + alpha * data[lo:hi]
            pred = Y[idx] @ X[u]
            # correct the baseline for observed entries: c(1-p)^2 - 1*(0-p)^2
            loss += float(np.sum(conf * (1.0 - pred) ** 2) - np.sum(pred ** 2))
        loss += reg * (float(np.sum(X ** 2)) + float(np.sum(Y ** 2)))
        return loss

    # ---------------- public ----------------
    def fit(self, user_items: csr_matrix, verbose: bool = True) -> ALSModel:
        cfg = self.cfg
        C = bm25_weight(user_items, cfg.bm25_k1, cfg.bm25_b) if cfg.use_bm25 else user_items
        C = C.tocsr().astype(np.float64)
        Ct = C.T.tocsr()

        rng = np.random.default_rng(cfg.seed)
        n_users, n_items = C.shape
        scale = 1.0 / np.sqrt(cfg.factors)
        self.user_factors = rng.normal(0, scale, (n_users, cfg.factors))
        self.item_factors = rng.normal(0, scale, (n_items, cfg.factors))

        for it in range(cfg.iterations):
            self.user_factors = self._solve_side(
                C, self.user_factors, self.item_factors, cfg.regularization, cfg.alpha)
            self.item_factors = self._solve_side(
                Ct, self.item_factors, self.user_factors, cfg.regularization, cfg.alpha)
            loss = self._loss(C)
            self.loss_history.append(loss)
            if verbose:
                print(f"  ALS iter {it + 1:>2}/{cfg.iterations}  loss={loss:,.1f}")

        self.user_factors = self.user_factors.astype(np.float32)
        self.item_factors = self.item_factors.astype(np.float32)
        return self

    def recommend_for_user(self, user_idx: int, seen: np.ndarray, k: int = 10) -> np.ndarray:
        scores = self.item_factors @ self.user_factors[user_idx]
        scores[seen] = -np.inf
        return np.argpartition(-scores, k)[:k][np.argsort(-scores[np.argpartition(-scores, k)[:k]])]

    def similar_items(self, item_idx: int, k: int = 10) -> tuple[np.ndarray, np.ndarray]:
        Y = self.item_factors
        norms = np.linalg.norm(Y, axis=1) + 1e-9
        sims = (Y @ Y[item_idx]) / (norms * norms[item_idx])
        top = np.argpartition(-sims, k + 1)[:k + 1]
        top = top[np.argsort(-sims[top])]
        top = top[top != item_idx][:k]
        return top, sims[top]


def solve_new_user(
    item_ids: np.ndarray,
    playcounts: np.ndarray,
    item_factors: np.ndarray,
    regularization: float = ALS.regularization,
    alpha: float = ALS.alpha,
    YtY: np.ndarray | None = None,
) -> np.ndarray:
    """Compute a single user's factor vector on the fly from their interaction
    history, without needing that user present in a stored `user_factors` array.

    This is the same regularised least-squares solve ALS uses internally for one
    side of the alternating update — see `ALSModel._solve_side`. It exists so the
    deployed app never has to hold a `user_factors` matrix for the full user base
    in memory. At production scale (here, ~962K users) that matrix would be
    hundreds of megabytes; shipping it to a free-tier host is neither necessary
    nor sensible, since any user's vector can be recovered in milliseconds from
    the (small) item factor matrix and that user's own history.

    Cost: O(nnz_u * f^2) once `YtY` (O(n_items * f^2), same for every user) is
    precomputed once and passed in — callers serving many users should compute
    it once with `precompute_YtY` and reuse it.
    """
    if len(item_ids) == 0:
        return np.zeros(item_factors.shape[1], dtype=np.float32)

    Y = item_factors[item_ids].astype(np.float64)
    conf = 1.0 + alpha * playcounts.astype(np.float64)
    f = Y.shape[1]

    if YtY is None:
        YtY = item_factors.astype(np.float64).T @ item_factors.astype(np.float64)
    A = YtY + regularization * np.eye(f) + Y.T @ (Y * (conf - 1.0)[:, None])
    b = Y.T @ conf
    return np.linalg.solve(A, b).astype(np.float32)


def precompute_YtY(item_factors: np.ndarray) -> np.ndarray:
    """Y^T Y over the full catalogue — the part of the ALS closed form that is
    identical for every user. Compute once per loaded model, not per request."""
    Yf = item_factors.astype(np.float64)
    return Yf.T @ Yf
