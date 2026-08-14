"""Build the collaborative ANN index from `artifacts/item_factors.npy`.

Split out from `run_pipeline.py train` so it can run after either training
path: the from-scratch `recsys/models/als.py` (small/medium data) or
`train_als_implicit.py` (large real datasets). Either one only needs to have
written `item_factors.npy` before this runs.

Usage:
    python scripts/train_als_implicit.py     # writes item_factors.npy
    python scripts/build_collab_ann.py       # indexes it
"""
from __future__ import annotations

import json

import numpy as np

from recsys.config import PATHS
from recsys.retrieval.ann import ANNIndex


def main() -> None:
    print(f"[build-ann] loading {PATHS.item_factors}")
    item_factors = np.load(PATHS.item_factors)

    idx = ANNIndex().build(item_factors)
    idx.save(PATHS.ann_collab)
    bench = idx.benchmark(n_queries=200, k=10)
    print(f"[build-ann] collab: {bench}")

    bench_path = PATHS.metrics.with_name("ann_benchmark.json")
    existing = {}
    if bench_path.exists():
        with open(bench_path) as f:
            existing = json.load(f)
    existing["collab"] = bench
    with open(bench_path, "w") as f:
        json.dump(existing, f, indent=2)
    print(f"[build-ann] saved -> {PATHS.ann_collab}")


if __name__ == "__main__":
    main()
