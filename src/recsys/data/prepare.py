"""Data cleaning + leave-last-out splitting.

Two things the original pipeline was missing and that every evaluation depends on:
  1. A single canonical item index shared by the content and collaborative towers.
     Previously the content matrix was indexed by DataFrame row order and the
     collaborative matrix by a separate `track_ids.npy`; keeping them aligned was
     implicit and fragile.
  2. A held-out test set. Without one there is no way to report a metric.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from ..config import EVAL

AUDIO_COLS = [
    "danceability", "energy", "loudness", "speechiness", "acousticness",
    "instrumentalness", "liveness", "valence", "tempo", "duration_ms",
]


def clean_songs(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise the song metadata table.

    Kept close to the original logic, but: `genre` is retained (it is a useful
    evaluation signal for intra-list diversity — dropping it threw away the only
    categorical label available for measuring whether recommendations are varied).
    """
    out = (
        df.drop_duplicates(subset="track_id")
        .fillna({"tags": "no_tags", "genre": "unknown"})
        .assign(
            name=lambda d: d["name"].astype(str).str.strip().str.lower(),
            artist=lambda d: d["artist"].astype(str).str.strip().str.lower(),
            tags=lambda d: d["tags"].astype(str).str.lower().str.replace(",", " ", regex=False),
            genre=lambda d: d["genre"].astype(str).str.lower(),
        )
        .reset_index(drop=True)
    )
    if "spotify_id" in out.columns:
        out = out.drop(columns=["spotify_id"])
    # Guard against degenerate rows that would produce all-zero feature vectors.
    out = out[out["duration_ms"].fillna(0) > 0].reset_index(drop=True)
    return out


def build_index(history: pd.DataFrame, songs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Restrict to tracks present in both tables and assign a single canonical
    integer `item_idx` (and `user_idx`). Returns (catalog, interactions)."""
    shared = set(history["track_id"].unique()) & set(songs["track_id"].unique())
    catalog = (
        songs[songs["track_id"].isin(shared)]
        .sort_values("track_id")
        .reset_index(drop=True)
        .assign(item_idx=lambda d: np.arange(len(d), dtype=np.int32))
    )
    item_map = dict(zip(catalog["track_id"], catalog["item_idx"], strict=False))

    h = history[history["track_id"].isin(shared)].copy()
    h["item_idx"] = h["track_id"].map(item_map).astype(np.int32)
    users = np.sort(h["user_id"].unique())
    user_map = {u: i for i, u in enumerate(users)}
    h["user_idx"] = h["user_id"].map(user_map).astype(np.int32)
    h["playcount"] = h["playcount"].astype(np.float32)

    interactions = (
        h.groupby(["user_idx", "item_idx"], as_index=False)["playcount"].sum()
    )
    return catalog, interactions


def to_csr(interactions: pd.DataFrame, n_users: int, n_items: int) -> csr_matrix:
    """User x Item sparse matrix.

    Note the shape is passed explicitly. The original code inferred it with
    `nunique()`, which silently produces an undersized matrix whenever an index
    value is absent from the aggregation — a latent off-by-N alignment bug.
    """
    return csr_matrix(
        (interactions["playcount"].values,
         (interactions["user_idx"].values, interactions["item_idx"].values)),
        shape=(n_users, n_items),
        dtype=np.float32,
    )


def leave_last_out_split(
    interactions: pd.DataFrame,
    min_interactions: int = EVAL.min_user_interactions,
    seed: int = EVAL.seed,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out one item per user for testing.

    The dataset carries no timestamps, so a strict temporal split is impossible;
    we hold out the user's single highest-playcount track (ties broken randomly).
    That is a deliberately *hard* target — it is the item the user actually
    engaged with most, not an easy random pick — and it is the standard protocol
    for implicit-feedback leave-one-out evaluation.
    """
    rng = np.random.default_rng(seed)
    df = interactions.copy()
    counts = df.groupby("user_idx")["item_idx"].transform("size")
    df = df[counts >= min_interactions]

    df["_tie"] = rng.random(len(df))
    df = df.sort_values(["user_idx", "playcount", "_tie"], ascending=[True, False, False])
    is_test = ~df.duplicated("user_idx", keep="first")

    test = df[is_test].drop(columns="_tie").reset_index(drop=True)
    train = df[~is_test].drop(columns="_tie").reset_index(drop=True)
    return train, test
