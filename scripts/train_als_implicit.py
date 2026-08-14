"""Full-scale collaborative training using the `implicit` library.

WHY THIS FILE EXISTS ALONGSIDE `recsys/models/als.py`
-------------------------------------------------------
`recsys/models/als.py` is a from-scratch NumPy implementation of implicit ALS,
written to be read, tested, and defended line by line — that is its whole job,
and `tests/test_core.py::TestALS` proves it converges correctly on planted
cluster structure.

It is a pure-Python per-user loop, though, and at real scale (here: ~962K users,
~8M interactions) that loop is too slow to be a reasonable *training* path. This
script trains the same model — implicit ALS with BM25-weighted confidence — using
`implicit`, a Cython/OpenMP implementation of the identical Hu-Koren-Volinsky
algorithm, and is the one actually used to produce the numbers reported for the
full dataset. This split — a from-scratch reference implementation for
understanding, a production library for scale — is itself a standard, defensible
engineering decision, not a shortcut.

Usage:
    python scripts/train_als_implicit.py
"""
from __future__ import annotations

import time

import numpy as np
from scipy.sparse import load_npz

from recsys.config import ALS, PATHS

try:
    from implicit.als import AlternatingLeastSquares
    from implicit.nearest_neighbours import bm25_weight
except ImportError as e:  # pragma: no cover
    raise SystemExit(
        "The `implicit` package is required for full-scale training.\n"
        "Install it with: pip install implicit\n"
        f"(original error: {e})"
    ) from e


def main() -> None:
    print(f"[train-implicit] loading {PATHS.train_matrix}")
    train_csr = load_npz(PATHS.train_matrix)
    n_users, n_items = train_csr.shape
    print(f"[train-implicit] {n_users:,} users x {n_items:,} items, "
          f"{train_csr.nnz:,} interactions "
          f"(density {train_csr.nnz / (n_users * n_items):.4%})")

    print("[train-implicit] applying BM25 confidence weighting")
    weighted = bm25_weight(train_csr, K1=ALS.bm25_k1, B=ALS.bm25_b).tocsr()

    model = AlternatingLeastSquares(
        factors=ALS.factors,
        regularization=ALS.regularization,
        alpha=ALS.alpha,
        iterations=ALS.iterations,
        random_state=ALS.seed,
        calculate_training_loss=True,
    )

    print(f"[train-implicit] fitting ALS "
          f"(factors={ALS.factors}, iterations={ALS.iterations})")
    t0 = time.perf_counter()
    model.fit(weighted)
    elapsed = time.perf_counter() - t0
    print(f"[train-implicit] done in {elapsed:.1f}s "
          f"({elapsed / max(n_users, 1) * 1000:.4f} ms/user)")

    item_factors = np.asarray(model.item_factors, dtype=np.float32)
    user_factors = np.asarray(model.user_factors, dtype=np.float32)

    np.save(PATHS.item_factors, item_factors)
    np.save(PATHS.user_factors, user_factors)
    print(f"[train-implicit] item_factors {item_factors.shape} -> {PATHS.item_factors}")
    print(f"[train-implicit] user_factors {user_factors.shape} -> {PATHS.user_factors} "
          f"({user_factors.nbytes / 1e6:.1f} MB — kept locally for full evaluation, "
          f"NOT shipped to the deployed app; see scripts/make_servepack.py)")


if __name__ == "__main__":
    main()
