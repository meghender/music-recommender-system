"""Ranking and beyond-accuracy metrics.

The original project reported nothing at all. These are the metrics an
evaluation section needs in order to make a defensible claim.

Accuracy:  HitRate@K, Precision@K, Recall@K, MAP@K, NDCG@K, MRR
Beyond-accuracy: Catalog Coverage, Novelty, Intra-List Diversity, Personalisation

The second group matters because accuracy alone is gameable: a recommender that
returns the 10 most popular tracks for every query scores respectably on Recall
and is useless as a product. Reporting coverage and novelty alongside accuracy is
what separates an evaluation from a vanity metric.
"""
from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------- accuracy
def hit_rate_at_k(recommended: np.ndarray, relevant: set, k: int) -> float:
    return float(len(set(recommended[:k]) & relevant) > 0)


def precision_at_k(recommended: np.ndarray, relevant: set, k: int) -> float:
    if k == 0:
        return 0.0
    return len(set(recommended[:k]) & relevant) / k


def recall_at_k(recommended: np.ndarray, relevant: set, k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(recommended[:k]) & relevant) / len(relevant)


def average_precision_at_k(recommended: np.ndarray, relevant: set, k: int) -> float:
    """AP@K — rewards placing relevant items early, not merely including them."""
    if not relevant:
        return 0.0
    hits, score = 0, 0.0
    for i, item in enumerate(recommended[:k]):
        if item in relevant:
            hits += 1
            score += hits / (i + 1)
    return score / min(len(relevant), k)


def dcg_at_k(recommended: np.ndarray, relevant: set, k: int) -> float:
    gains = [1.0 / np.log2(i + 2) for i, item in enumerate(recommended[:k]) if item in relevant]
    return float(sum(gains))


def ndcg_at_k(recommended: np.ndarray, relevant: set, k: int) -> float:
    """Normalised DCG — the standard primary metric for implicit-feedback ranking."""
    if not relevant:
        return 0.0
    ideal = sum(1.0 / np.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg_at_k(recommended, relevant, k) / ideal if ideal > 0 else 0.0


def reciprocal_rank(recommended: np.ndarray, relevant: set) -> float:
    for i, item in enumerate(recommended):
        if item in relevant:
            return 1.0 / (i + 1)
    return 0.0


# -------------------------------------------------------- beyond accuracy
def catalog_coverage(all_recommended: list[np.ndarray], n_items: int) -> float:
    """Fraction of the catalogue that ever appears in any recommendation list.
    A system with 2% coverage is recycling the same few hundred tracks."""
    seen = set()
    for r in all_recommended:
        seen.update(np.asarray(r).tolist())
    return len(seen) / n_items if n_items else 0.0


def novelty(all_recommended: list[np.ndarray], popularity: np.ndarray) -> float:
    """Mean self-information -log2(p(i)) of recommended items.

    Higher = the system is surfacing less obvious tracks. This is the metric that
    exposes a popularity-biased recommender hiding behind a decent Recall score.
    """
    total = popularity.sum()
    if total <= 0:
        return 0.0
    p = np.clip(popularity / total, 1e-12, None)
    info = -np.log2(p)
    vals = [info[np.asarray(r, dtype=int)].mean() for r in all_recommended if len(r)]
    return float(np.mean(vals)) if vals else 0.0


def intra_list_diversity(all_recommended: list[np.ndarray], embeddings: np.ndarray) -> float:
    """Mean pairwise cosine *distance* within each recommendation list."""
    E = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-9)
    vals = []
    for r in all_recommended:
        r = np.asarray(r, dtype=int)
        if len(r) < 2:
            continue
        S = E[r] @ E[r].T
        iu = np.triu_indices(len(r), k=1)
        vals.append(float(1.0 - S[iu].mean()))
    return float(np.mean(vals)) if vals else 0.0


def personalisation(all_recommended: list[np.ndarray]) -> float:
    """1 - mean Jaccard overlap between different users' recommendation lists.

    Near 0 means everyone receives essentially the same list. Sampled for
    tractability on large evaluation sets.
    """
    lists = [set(np.asarray(r).tolist()) for r in all_recommended if len(r)]
    n = len(lists)
    if n < 2:
        return 0.0
    rng = np.random.default_rng(0)
    pairs = min(20_000, n * (n - 1) // 2)
    a = rng.integers(0, n, pairs)
    b = rng.integers(0, n, pairs)
    sims = []
    for i, j in zip(a, b, strict=False):
        if i == j:
            continue
        u = lists[i] | lists[j]
        if u:
            sims.append(len(lists[i] & lists[j]) / len(u))
    return float(1.0 - np.mean(sims)) if sims else 0.0


def evaluate_ranking(
    recommended_lists: list[np.ndarray],
    relevant_sets: list[set],
    k_values=(5, 10, 20),
) -> dict[str, float]:
    """Aggregate accuracy metrics over all evaluation users."""
    out: dict[str, float] = {}
    for k in k_values:
        out[f"HitRate@{k}"] = float(np.mean([hit_rate_at_k(r, s, k)
                                             for r, s in zip(recommended_lists, relevant_sets, strict=False)]))
        out[f"Precision@{k}"] = float(np.mean([precision_at_k(r, s, k)
                                               for r, s in zip(recommended_lists, relevant_sets, strict=False)]))
        out[f"Recall@{k}"] = float(np.mean([recall_at_k(r, s, k)
                                            for r, s in zip(recommended_lists, relevant_sets, strict=False)]))
        out[f"MAP@{k}"] = float(np.mean([average_precision_at_k(r, s, k)
                                         for r, s in zip(recommended_lists, relevant_sets, strict=False)]))
        out[f"NDCG@{k}"] = float(np.mean([ndcg_at_k(r, s, k)
                                          for r, s in zip(recommended_lists, relevant_sets, strict=False)]))
    out["MRR"] = float(np.mean([reciprocal_rank(r, s)
                                for r, s in zip(recommended_lists, relevant_sets, strict=False)]))
    return out
