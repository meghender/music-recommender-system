"""Service layer between the trained artifacts and the UI.

Deploy-safe by construction: nothing here requires a full `user_factors` or
`train_matrix` in memory. Item-level artifacts (factors, embeddings, ANN
indices) are one row per catalogue item and stay small regardless of user base
size. Personalisation for a listener comes from a sampled `demo_users.parquet`
pool (see `scripts/make_servepack.py`) plus an on-the-fly ALS solve
(`recsys.models.als.solve_new_user`) — the same closed form ALS uses internally,
computed for one user in milliseconds rather than stored for all of them.

If you're running the full local pipeline (`train_matrix.npz` present) instead
of the servepack, the service transparently falls back to deriving popularity
from it — useful for local development against the whole dataset before
packing a deploy-safe subset.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import PATHS
from .models.fusion import fuse
from .models.recommenders import CollaborativeRecommender, ContentRecommender, HybridRecommender
from .models.user_models import OnTheFlyALS, UserContentProfile


@dataclass
class Bundle:
    catalog: pd.DataFrame
    content_emb: np.ndarray
    item_factors: np.ndarray
    popularity: np.ndarray
    demo_users: pd.DataFrame | None    # deploy-safe personalisation pool
    metrics: dict | None
    sweep: list | None
    ann_bench: dict | None
    deploy_mode: bool                  # True if serving from the small servepack

    @property
    def n_items(self) -> int:
        return len(self.catalog)


def _maybe_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


def load_bundle() -> Bundle:
    catalog = pd.read_parquet(PATHS.catalog)
    emb = np.load(PATHS.content_matrix.with_suffix(".npy"))
    item_factors = np.load(PATHS.item_factors)

    demo_users = None
    if PATHS.demo_users.exists():
        demo_users = pd.read_parquet(PATHS.demo_users)

    if PATHS.popularity.exists():
        popularity = np.load(PATHS.popularity)
        deploy_mode = True
    elif PATHS.train_matrix.exists():
        from scipy.sparse import load_npz
        train_csr = load_npz(PATHS.train_matrix)
        popularity = np.asarray(train_csr.sum(axis=0)).ravel().astype(np.float32)
        deploy_mode = False
    else:
        popularity = np.ones(len(catalog), dtype=np.float32)
        deploy_mode = True

    return Bundle(
        catalog=catalog,
        content_emb=emb,
        item_factors=item_factors,
        popularity=popularity,
        demo_users=demo_users,
        metrics=_maybe_json(PATHS.metrics),
        sweep=_maybe_json(PATHS.sweep),
        ann_bench=_maybe_json(PATHS.metrics.with_name("ann_benchmark.json")),
        deploy_mode=deploy_mode,
    )


class RecommenderService:
    """Everything the UI needs. Item-to-item retrieval works over the full
    catalogue regardless of mode; personalisation works over the demo pool,
    computed on the fly per listener rather than precomputed for every one of
    the (potentially hundreds of thousands of) real users."""

    def __init__(self, bundle: Bundle):
        self.b = bundle
        self.content = ContentRecommender(bundle.content_emb)
        self.collab = CollaborativeRecommender(bundle.item_factors)
        self.u_als = OnTheFlyALS(bundle.item_factors)
        self.u_content = UserContentProfile(bundle.content_emb)

    @property
    def n_listeners(self) -> int:
        return len(self.b.demo_users) if self.b.demo_users is not None else 0

    # ---------------- item-to-item ----------------
    def similar(self, item_idx: int, k: int, w_content: float,
                strategy: str = "rrf", mmr_lambda: float | None = None) -> pd.DataFrame:
        model = HybridRecommender(self.content, self.collab, w_content,
                                  strategy, mmr_lambda)
        idx, scores = model.similar_items(item_idx, k=k)

        c_scores = self.content.scores(item_idx)
        b_scores = self.collab.scores(item_idx)
        c_rank = self._rank_of(c_scores, idx)
        b_rank = self._rank_of(b_scores, idx)

        c_contrib = w_content / (60.0 + c_rank)
        b_contrib = (1.0 - w_content) / (60.0 + b_rank)
        total = c_contrib + b_contrib
        total[total == 0] = 1.0

        out = self.b.catalog.iloc[idx].copy().reset_index(drop=True)
        out["score"] = scores
        out["content_share"] = c_contrib / total
        out["collab_share"] = b_contrib / total
        out["content_rank"] = c_rank + 1
        out["collab_rank"] = b_rank + 1
        out["item_idx"] = idx
        out["play_count"] = self.b.popularity[idx]
        return out

    @staticmethod
    def _rank_of(scores: np.ndarray, idx: np.ndarray) -> np.ndarray:
        order = np.argsort(-scores, kind="stable")
        ranks = np.empty(len(scores), dtype=np.int64)
        ranks[order] = np.arange(len(scores))
        return ranks[idx]

    # ---------------- personalised (demo pool, on the fly) ----------------
    def listener_ids(self) -> list[int]:
        if self.b.demo_users is None:
            return []
        return self.b.demo_users["demo_id"].tolist()

    def _listener_row(self, demo_id: int) -> pd.Series:
        if self.b.demo_users is None:
            raise RuntimeError(
                "No demo listener pool loaded — run `python scripts/make_servepack.py`.")
        return self.b.demo_users.loc[self.b.demo_users["demo_id"] == demo_id].iloc[0]

    def for_user(self, demo_id: int, k: int, w_content: float,
                strategy: str = "rrf") -> pd.DataFrame:
        row = self._listener_row(demo_id)
        item_ids = np.asarray(row["item_idx"], dtype=np.int64)
        plays = np.asarray(row["plays"], dtype=np.float32)

        c_scores = self.content.E @ self.u_content.profile_from_items(item_ids, plays)
        b_scores = self.u_als.score_from_history(item_ids, plays)
        fused = fuse(c_scores, b_scores, w_content, strategy)
        fused[item_ids] = -np.inf

        kk = min(k, int(np.isfinite(fused).sum()))
        top = np.argpartition(-fused, kk - 1)[:kk]
        top = top[np.argsort(-fused[top])]

        out = self.b.catalog.iloc[top].copy().reset_index(drop=True)
        out["score"] = fused[top]
        out["item_idx"] = top
        out["play_count"] = self.b.popularity[top]
        return out

    def history_frame(self, demo_id: int) -> pd.DataFrame:
        row = self._listener_row(demo_id)
        item_ids = np.asarray(row["item_idx"], dtype=np.int64)
        plays = np.asarray(row["plays"], dtype=np.float32)
        out = self.b.catalog.iloc[item_ids].copy().reset_index(drop=True)
        out["plays"] = plays
        return out.sort_values("plays", ascending=False).reset_index(drop=True)

    # ---------------- lookup ----------------
    def search(self, query: str, limit: int = 30) -> pd.DataFrame:
        q = (query or "").strip().lower()
        cat = self.b.catalog
        if not q:
            pop_order = np.argsort(-self.b.popularity)[:limit]
            return cat.iloc[pop_order]
        mask = (cat["name"].str.contains(q, regex=False, na=False) |
                cat["artist"].str.contains(q, regex=False, na=False))
        hits = cat[mask]
        if hits.empty:
            return hits
        return hits.iloc[np.argsort(-self.b.popularity[hits["item_idx"].to_numpy()])][:limit]
