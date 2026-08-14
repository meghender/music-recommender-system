"""Regression gate: fail CI if the tuned hybrid stops beating the baseline.

A metrics file that nobody checks is documentation, not a guardrail. This turns
the evaluation into a test: if a change to feature engineering, fusion or ALS
degrades the model below the popularity baseline, the build fails.
"""
from __future__ import annotations

import json
import sys

from recsys.config import PATHS

MIN_LIFT_OVER_BASELINE = 1.5   # tuned hybrid must beat popularity by this factor


def main() -> int:
    with open(PATHS.metrics) as f:
        payload = json.load(f)
    sampled = payload["results"]["sampled_negatives"]

    baseline = next(v["NDCG@10"] for k, v in sampled.items() if "Popularity" in k)
    best_name, best = max(
        ((k, v["NDCG@10"]) for k, v in sampled.items() if "Popularity" not in k),
        key=lambda kv: kv[1])

    lift = best / baseline if baseline > 0 else float("inf")
    print(f"best model      : {best_name}")
    print(f"NDCG@10         : {best:.4f}")
    print(f"baseline NDCG@10: {baseline:.4f}")
    print(f"lift            : {lift:.2f}x (gate: {MIN_LIFT_OVER_BASELINE}x)")

    if lift < MIN_LIFT_OVER_BASELINE:
        print("FAIL: model no longer clears the popularity baseline by enough.")
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
