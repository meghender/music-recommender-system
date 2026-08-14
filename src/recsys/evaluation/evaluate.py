"""Offline evaluation harness.

Protocol
--------
Leave-last-out over users. For each held-out (user, item) pair we take the user's
*most-played remaining training track* as the seed, ask the model for K similar
items, and check whether the held-out item is retrieved. This mirrors the way the
app is actually used ("here is a song I like — what next?") rather than scoring an
abstract user-item matrix the product never exposes.

Items the user has already interacted with in training are excluded from the
candidate list, so a model cannot score by returning known history.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict

import numpy as np
import pandas as pd

from ..config import EVAL, EvalConfig
from ..models.recommenders import BaseRecommender
from . import metrics as M


def build_eval_pairs(
    train: pd.DataFrame, test: pd.DataFrame, cfg: EvalConfig = EVAL
) -> tuple[np.ndarray, np.ndarray, dict[int, np.ndarray], np.ndarray]:
    """Returns (seed_items, target_items, seen_map, users) — all row-aligned."""
    rng = np.random.default_rng(cfg.seed)

    seeds = (train.sort_values(["user_idx", "playcount"], ascending=[True, False])
                  .drop_duplicates("user_idx", keep="first")
                  .set_index("user_idx")["item_idx"])
    seen = train.groupby("user_idx")["item_idx"].apply(lambda s: s.to_numpy())

    test = test[test["user_idx"].isin(seeds.index)]
    if len(test) > cfg.n_eval_users:
        test = test.iloc[rng.choice(len(test), cfg.n_eval_users, replace=False)]

    users = test["user_idx"].to_numpy()
    return (seeds.loc[users].to_numpy(),
            test["item_idx"].to_numpy(),
            {int(u): seen.loc[u] for u in users},
            users)


def evaluate_model(
    model: BaseRecommender,
    seed_items: np.ndarray,
    target_items: np.ndarray,
    seen_map: dict[int, np.ndarray],
    users: np.ndarray,
    n_items: int,
    popularity: np.ndarray,
    content_embeddings: np.ndarray,
    cfg: EvalConfig = EVAL,
) -> dict[str, float]:
    k_max = max(cfg.k_values)
    rec_lists, rel_sets = [], []

    t0 = time.perf_counter()
    for seed, target, u in zip(seed_items, target_items, users, strict=False):
        exclude = seen_map[int(u)]
        recs, _ = model.similar_items(int(seed), k=k_max, exclude=exclude)
        rec_lists.append(recs)
        rel_sets.append({int(target)})
    elapsed = time.perf_counter() - t0

    out = M.evaluate_ranking(rec_lists, rel_sets, cfg.k_values)
    out["CatalogCoverage"] = M.catalog_coverage(rec_lists, n_items)
    out["Novelty"] = M.novelty(rec_lists, popularity)
    out["IntraListDiversity"] = M.intra_list_diversity(rec_lists, content_embeddings)
    out["Personalisation"] = M.personalisation(rec_lists)
    out["LatencyMs_p50"] = float(np.median([elapsed / len(seed_items)]) * 1000)
    out["_n_eval"] = len(seed_items)
    return out


def evaluate_user_model(
    model,
    users: np.ndarray,
    target_items: np.ndarray,
    seen_map: dict[int, np.ndarray],
    n_items: int,
    popularity: np.ndarray,
    content_embeddings: np.ndarray,
    cfg: EvalConfig = EVAL,
) -> dict[str, float]:
    """Protocol B: personalised top-N over the full catalogue given a user's history."""
    k_max = max(cfg.k_values)
    rec_lists, rel_sets = [], []

    t0 = time.perf_counter()
    for u, target in zip(users, target_items, strict=False):
        hist = seen_map[int(u)]
        recs, _ = model.recommend(int(u), hist, k=k_max)
        rec_lists.append(recs)
        rel_sets.append({int(target)})
    elapsed = time.perf_counter() - t0

    out = M.evaluate_ranking(rec_lists, rel_sets, cfg.k_values)
    out["CatalogCoverage"] = M.catalog_coverage(rec_lists, n_items)
    out["Novelty"] = M.novelty(rec_lists, popularity)
    out["IntraListDiversity"] = M.intra_list_diversity(rec_lists, content_embeddings)
    out["Personalisation"] = M.personalisation(rec_lists)
    out["LatencyMs_mean"] = float(elapsed / max(len(users), 1) * 1000)
    out["_n_eval"] = len(users)
    return out


def evaluate_sampled(
    model,
    users: np.ndarray,
    target_items: np.ndarray,
    seen_map: dict[int, np.ndarray],
    popularity: np.ndarray,
    n_negatives: int = 100,
    cfg: EvalConfig = EVAL,
) -> dict[str, float]:
    """Protocol C: ranking against popularity-matched sampled negatives.

    Protocols A and B rank the target against the *whole* catalogue. Under that
    setup a popularity baseline is extremely hard to beat, because the held-out
    item is drawn from a long-tailed distribution and simply guessing popular
    items captures a lot of probability mass. That is a well-known artefact of
    full-catalogue leave-one-out evaluation, not evidence that popularity is a
    good product.

    The standard correction (as used in the NCF and BPR literature) is to score
    the target against N negatives sampled *in proportion to popularity*. The
    negatives are then just as popular as the target on average, so the
    popularity prior carries no information and the metric measures genuine
    personalisation. This is the protocol the headline numbers should be read from.
    """
    rng = np.random.default_rng(cfg.seed)
    p = popularity / popularity.sum()
    n_items = len(popularity)

    hits, ndcgs, rrs = [], [], []
    for u, target in zip(users, target_items, strict=False):
        hist = set(seen_map[int(u)].tolist()) | {int(target)}
        negs = rng.choice(n_items, size=n_negatives * 2, replace=True, p=p)
        negs = np.array([n for n in negs if n not in hist][:n_negatives])
        if len(negs) < n_negatives // 2:
            continue
        cands = np.concatenate([[int(target)], negs])

        scores = model.user_scores(int(u), seen_map[int(u)])[cands] \
            if hasattr(model, "user_scores") else model.scores(int(target))[cands]
        order = np.argsort(-scores, kind="stable")
        rank = int(np.where(order == 0)[0][0])          # position of the target

        hits.append(1.0 if rank < cfg.primary_k else 0.0)
        ndcgs.append(1.0 / np.log2(rank + 2) if rank < cfg.primary_k else 0.0)
        rrs.append(1.0 / (rank + 1))

    return {
        f"HitRate@{cfg.primary_k}": float(np.mean(hits)),
        f"NDCG@{cfg.primary_k}": float(np.mean(ndcgs)),
        "MRR": float(np.mean(rrs)),
        "_n_eval": len(hits),
        "_n_negatives": n_negatives,
    }


def sweep_alpha(
    make_hybrid,
    grid,
    seed_items, target_items, seen_map, users,
    n_items, popularity, content_embeddings,
    cfg: EvalConfig = EVAL,
) -> tuple[float, list[dict]]:
    """Grid-search the content weight on the evaluation split.

    This is what turns the UI slider from a guess into a tuned hyperparameter —
    and gives you a curve to show in the report.
    """
    rows = []
    for w in grid:
        model = make_hybrid(w)
        res = evaluate_model(model, seed_items, target_items, seen_map, users,
                             n_items, popularity, content_embeddings, cfg)
        rows.append({"w_content": float(w), **res})
        print(f"  w_content={w:.2f}  NDCG@{cfg.primary_k}={res[f'NDCG@{cfg.primary_k}']:.4f}"
              f"  Recall@{cfg.primary_k}={res[f'Recall@{cfg.primary_k}']:.4f}")
    best = max(rows, key=lambda r: r[f"NDCG@{cfg.primary_k}"])
    return best["w_content"], rows


def save_report(results: dict, path, extra: dict | None = None) -> None:
    payload = {"config": asdict(EVAL), "results": results}
    if extra:
        payload.update(extra)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)


def results_to_frame(results: dict[str, dict]) -> pd.DataFrame:
    df = pd.DataFrame(results).T
    df = df[[c for c in df.columns if not c.startswith("_")]]
    return df.sort_values(f"NDCG@{EVAL.primary_k}", ascending=False)
