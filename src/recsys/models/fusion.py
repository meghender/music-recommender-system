"""Score fusion for the hybrid recommender.

WHY THE ORIGINAL FUSION WAS WRONG
---------------------------------
The original combined the two towers as

    w * minmax(content_scores) + (1 - w) * minmax(collab_scores)

Min-max scaling maps both vectors onto [0, 1], but it does *not* make them
comparable, because it does not touch their *distributions*:

* Content cosine over a dense embedding is roughly bell-shaped, centred near 0.1
  with most mass in [0, 0.4].
* Collaborative cosine over a sparse co-occurrence matrix is spiky: >99% of
  entries are exactly 0 (no shared listeners at all), with a thin tail near 1.

After min-max the collaborative vector is ~0 almost everywhere and ~1 for a few
dozen items, while the content vector sits in a diffuse mid-range band. The sum
is therefore dominated by the collaborative spikes for essentially any w < 0.95 —
the slider was mostly cosmetic, and the user's "50/50" was in reality closer to
95/5. Min-max is also unbounded in sensitivity to a single outlier: one anomalous
score rescales the whole vector.

FIXES PROVIDED HERE
-------------------
* `zscore_fuse`  — standardise each score vector to zero mean / unit variance
  before the convex combination, so w is an honest mixing weight.
* `rrf_fuse`     — Reciprocal Rank Fusion (Cormack et al., SIGIR 2009). Uses only
  *ranks*, so it is completely immune to distribution mismatch, and is the more
  robust default when the two towers disagree about scale. This is what the
  evaluation harness selects as the production strategy.

Both are tuned by `evaluation/evaluate.py` rather than being set by hand.
"""
from __future__ import annotations

import numpy as np


def zscore(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64).ravel()
    sd = x.std()
    return np.zeros_like(x) if sd < 1e-12 else (x - x.mean()) / sd


def minmax(x: np.ndarray) -> np.ndarray:
    """Retained only so the evaluation harness can quantify how much worse it is."""
    x = np.asarray(x, dtype=np.float64).ravel()
    lo, hi = x.min(), x.max()
    return np.zeros_like(x) if hi - lo < 1e-12 else (x - lo) / (hi - lo)


def zscore_fuse(content: np.ndarray, collab: np.ndarray, w_content: float) -> np.ndarray:
    """Convex combination of distribution-matched scores."""
    return w_content * zscore(content) + (1.0 - w_content) * zscore(collab)


def minmax_fuse(content: np.ndarray, collab: np.ndarray, w_content: float) -> np.ndarray:
    return w_content * minmax(content) + (1.0 - w_content) * minmax(collab)


def _ranks(scores: np.ndarray) -> np.ndarray:
    """0-based rank of each element, best (highest score) = 0."""
    order = np.argsort(-np.asarray(scores).ravel(), kind="stable")
    r = np.empty(len(order), dtype=np.int64)
    r[order] = np.arange(len(order))
    return r


def rrf_fuse(
    content: np.ndarray, collab: np.ndarray, w_content: float, k: float = 60.0
) -> np.ndarray:
    """Weighted Reciprocal Rank Fusion.

    score(i) = w / (k + rank_content(i)) + (1 - w) / (k + rank_collab(i))

    k damps the influence of the very top ranks; 60 is the value from the original
    paper and is not sensitive within roughly [20, 100].
    """
    rc, rb = _ranks(content), _ranks(collab)
    return w_content / (k + rc) + (1.0 - w_content) / (k + rb)


FUSION_FNS = {
    "rrf": rrf_fuse,
    "zscore": zscore_fuse,
    "minmax": minmax_fuse,   # baseline / ablation only
}


def fuse(content: np.ndarray, collab: np.ndarray, w_content: float,
         strategy: str = "rrf") -> np.ndarray:
    if strategy not in FUSION_FNS:
        raise ValueError(f"unknown fusion strategy {strategy!r}; "
                         f"expected one of {sorted(FUSION_FNS)}")
    return FUSION_FNS[strategy](content, collab, w_content)


def mmr_rerank(
    scores: np.ndarray, embeddings: np.ndarray, candidates: np.ndarray,
    k: int, lambda_: float = 0.7,
) -> np.ndarray:
    """Maximal Marginal Relevance re-ranking for genuine diversity.

    The original app exposed a slider labelled "Diversity" that actually shifted
    weight toward collaborative filtering — which *increases* popularity bias and
    tends to make results less diverse, the opposite of the label. MMR is the
    correct mechanism: it greedily trades relevance against dissimilarity to the
    items already selected.

        MMR = argmax_{i in C\\S} [ lambda * rel(i) - (1-lambda) * max_{j in S} sim(i,j) ]
    """
    if len(candidates) <= k:
        return candidates
    rel = scores[candidates]
    rel = (rel - rel.min()) / (np.ptp(rel) + 1e-12)
    E = embeddings[candidates]
    E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)

    selected = [int(np.argmax(rel))]
    max_sim = E @ E[selected[0]]
    for _ in range(k - 1):
        mmr = lambda_ * rel - (1.0 - lambda_) * max_sim
        mmr[selected] = -np.inf
        nxt = int(np.argmax(mmr))
        selected.append(nxt)
        max_sim = np.maximum(max_sim, E @ E[nxt])
    return candidates[selected]
