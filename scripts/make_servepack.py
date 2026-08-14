"""Build the deploy-safe artifact pack.

The full pipeline (`prepare` -> `train` -> `evaluate`) produces artifacts sized
for offline use on your own machine — in particular `train_matrix.npz` (the full
user x item interaction matrix) and, if you trained with the full `user_factors`
saved, a per-user factor matrix that at real scale (here ~962K users x 128
factors) is roughly half a gigabyte. None of that belongs in a git repo destined
for a free-tier host: GitHub hard-blocks files over 100MB, and Streamlit
Community Cloud's free tier has about 1GB of RAM for the whole app.

This script produces the small subset actually needed to *serve* the app:

- `artifacts/popularity.npy`        — one float per item (tiny)
- `artifacts/demo_users.parquet`    — a sampled pool of listeners with their
                                       interaction history, for the "For a
                                       listener" tab

Item factors, content embeddings and the ANN indices are already small (one row
per item, not per user) and are left as the `train` stage produced them.

The demo pool is stratified by activity level (light / medium / heavy
listeners) so the personalisation tab shows a realistic range of users rather
than only the most active ones, which would make every demo user look similar.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy.sparse import load_npz

from recsys.config import PATHS


def stratified_user_sample(nnz_per_user: np.ndarray, n_sample: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    order = np.argsort(nnz_per_user)
    n = len(order)
    tiers = {
        "light": order[: n // 3],
        "medium": order[n // 3: 2 * n // 3],
        "heavy": order[2 * n // 3:],
    }
    per_tier = n_sample // 3
    picked = []
    for name, idx in tiers.items():
        idx = idx[nnz_per_user[idx] >= 3]           # need at least a few plays to be useful
        take = min(per_tier, len(idx))
        picked.append(rng.choice(idx, take, replace=False))
        print(f"[servepack]   {name}: sampled {take} of {len(idx)} eligible users")
    return np.concatenate(picked)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-users", type=int, default=5000,
                    help="Size of the demo listener pool shipped with the app.")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    print(f"[servepack] loading {PATHS.train_matrix}")
    train_csr = load_npz(PATHS.train_matrix)
    n_users, n_items = train_csr.shape

    popularity = np.asarray(train_csr.sum(axis=0)).ravel().astype(np.float32)
    np.save(PATHS.popularity, popularity)
    print(f"[servepack] popularity.npy  ({popularity.nbytes / 1e6:.2f} MB)")

    nnz_per_user = np.diff(train_csr.indptr)
    sampled = stratified_user_sample(nnz_per_user, args.n_users, args.seed)

    rows = []
    for demo_id, u in enumerate(sampled):
        lo, hi = train_csr.indptr[u], train_csr.indptr[u + 1]
        item_idx = train_csr.indices[lo:hi].astype(np.int32)
        plays = train_csr.data[lo:hi].astype(np.float32)
        rows.append({
            "demo_id": demo_id,
            "source_user_idx": int(u),        # traceable back to the real user, not shown in UI
            "item_idx": item_idx.tolist(),
            "plays": plays.tolist(),
            "n_tracks": len(item_idx),
        })
    demo_df = pd.DataFrame(rows)
    demo_df.to_parquet(PATHS.demo_users, index=False)

    size_mb = PATHS.demo_users.stat().st_size / 1e6
    print(f"[servepack] demo_users.parquet: {len(demo_df):,} listeners, "
          f"{demo_df['n_tracks'].mean():.0f} avg tracks each ({size_mb:.2f} MB)")
    print(f"[servepack] catalogue={n_items:,} items  (item_factors / content "
          f"embeddings already sized per-item, no change needed)")

    total_mb = sum(
        p.stat().st_size for p in PATHS.item_factors.parent.glob("*")
        if p.name != "user_factors.npy"
    ) / 1e6
    print(f"[servepack] artifacts/ deploy footprint (excluding full user_factors.npy): "
          f"~{total_mb:.1f} MB")


if __name__ == "__main__":
    main()
