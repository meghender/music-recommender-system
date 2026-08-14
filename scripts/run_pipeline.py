"""End-to-end pipeline: prepare -> train -> evaluate -> report.

Each stage is a separate subcommand so DVC can cache them independently.

    python scripts/run_pipeline.py prepare
    python scripts/run_pipeline.py train
    python scripts/run_pipeline.py evaluate
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd
from scipy.sparse import load_npz, save_npz

from recsys.config import ALS, CONTENT, EVAL, PATHS
from recsys.data.prepare import build_index, clean_songs, to_csr, train_val_test_split
from recsys.evaluation.evaluate import (
    build_eval_pairs,
    evaluate_model,
    evaluate_sampled,
    evaluate_user_model,
    results_to_frame,
    save_report,
    sweep_alpha,
)
from recsys.features.content import ContentEncoder
from recsys.models.als import ALSModel
from recsys.models.recommenders import (
    CollaborativeRecommender,
    ContentRecommender,
    CosineCollabRecommender,
    HybridRecommender,
    PopularityRecommender,
)
from recsys.models.user_models import (
    UserALS,
    UserContentProfile,
    UserHybrid,
    UserPopularity,
)
from recsys.retrieval.ann import ANNIndex


def stage_prepare() -> None:
    print("[prepare] loading raw data")
    songs = pd.read_csv(PATHS.raw_music)
    history = pd.read_csv(PATHS.raw_history)

    songs = clean_songs(songs)
    catalog, interactions = build_index(history, songs)

    n_users = int(interactions["user_idx"].max()) + 1
    n_items = len(catalog)

    # Three-way split (fixes a tuning leak): train fits the models, val is what
    # the fusion-weight sweep is scored against, test is touched exactly once
    # at the end to report the number chosen on val. See
    # recsys.data.prepare.train_val_test_split for why the old two-way split
    # (tune and report on the same holdout) was a leak.
    train, val, test = train_val_test_split(interactions)
    train_csr = to_csr(train, n_users, n_items)

    catalog.to_parquet(PATHS.catalog, index=False)
    interactions.to_parquet(PATHS.interactions, index=False)
    val.to_parquet(PATHS.val_holdout, index=False)
    test.to_parquet(PATHS.test_holdout, index=False)
    train.to_parquet(PATHS.test_holdout.with_name("train_interactions.parquet"), index=False)
    save_npz(PATHS.train_matrix, train_csr)

    print(f"[prepare] catalog={n_items:,} items  users={n_users:,}  "
          f"train={len(train):,}  val={len(val):,}  test={len(test):,}  "
          f"density={train_csr.nnz / (n_users * n_items):.4%}")


def stage_train(skip_als: bool = False) -> None:
    catalog = pd.read_parquet(PATHS.catalog)

    print("[train] fitting content encoder")
    enc = ContentEncoder(CONTENT)
    emb = enc.fit_transform(catalog)
    enc.save(PATHS.content_transformer)
    np.save(PATHS.content_matrix.with_suffix(".npy"), emb)
    print(f"[train] content embeddings: {emb.shape}")

    print("[train] building content ANN index")
    content_idx = ANNIndex().build(emb)
    content_idx.save(PATHS.ann_content)
    content_bench = content_idx.benchmark(n_queries=200, k=10)
    print(f"[train]   content: {content_bench}")
    bench = {"content": content_bench}

    if skip_als:
        print("[train] --skip-als set: not fitting the from-scratch ALS model.")
        print("[train] Run scripts/train_als_implicit.py for large real datasets, "
              "then scripts/build_collab_ann.py to index the resulting factors.")
    else:
        train_csr = load_npz(PATHS.train_matrix)
        n_users = train_csr.shape[0]
        if n_users > 50_000:
            print(f"[train] WARNING: {n_users:,} users. The from-scratch ALS "
                  f"(recsys/models/als.py) is a pure-Python per-user loop — at "
                  f"this scale it will be very slow. Consider Ctrl-C and running "
                  f"`python scripts/train_als_implicit.py` instead (same model, "
                  f"Cython/OpenMP backend, minutes not hours).")
        print("[train] fitting ALS")
        als = ALSModel(ALS).fit(train_csr, verbose=True)
        np.save(PATHS.item_factors, als.item_factors)
        np.save(PATHS.user_factors, als.user_factors)

        print("[train] building collaborative ANN index")
        collab_idx = ANNIndex().build(als.item_factors)
        collab_idx.save(PATHS.ann_collab)
        collab_bench = collab_idx.benchmark(n_queries=200, k=10)
        print(f"[train]   collab: {collab_bench}")
        bench["collab"] = collab_bench

    with open(PATHS.metrics.with_name("ann_benchmark.json"), "w") as f:
        json.dump(bench, f, indent=2)


def stage_evaluate() -> None:
    catalog = pd.read_parquet(PATHS.catalog)
    train = pd.read_parquet(PATHS.test_holdout.with_name("train_interactions.parquet"))
    val = pd.read_parquet(PATHS.val_holdout)
    test = pd.read_parquet(PATHS.test_holdout)
    train_csr = load_npz(PATHS.train_matrix)
    emb = np.load(PATHS.content_matrix.with_suffix(".npy"))
    item_factors = np.load(PATHS.item_factors)

    n_items = len(catalog)
    popularity = np.asarray(train_csr.sum(axis=0)).ravel()

    # Tuning fold: every weight sweep below is scored against this, never test.
    val_seeds, val_targets, val_seen_map, val_users = build_eval_pairs(train, val)
    # Reporting fold: touched exactly once per model, after every weight is
    # already fixed. `train_and_val` is used as history so a real (but held-out
    # for tuning) val interaction can't spuriously appear as a false negative.
    train_and_val = pd.concat([train, val], ignore_index=True)
    seeds, targets, seen_map, users = build_eval_pairs(train_and_val, test)
    print(f"[eval] {len(val_seeds):,} validation users (tuning)  |  "
          f"{len(seeds):,} test users (reporting)")

    content = ContentRecommender(emb)
    collab = CollaborativeRecommender(item_factors)
    collab_cos = CosineCollabRecommender(train_csr)
    popular = PopularityRecommender(train_csr)

    def run(model):
        return evaluate_model(model, seeds, targets, seen_map, users,
                              n_items, popularity, emb)

    print("\n[eval] sweeping hybrid content weight on VALIDATION (RRF fusion)")
    best_w, sweep_rows = sweep_alpha(
        lambda w: HybridRecommender(content, collab, w, "rrf"),
        EVAL.alpha_grid, val_seeds, val_targets, val_seen_map, val_users,
        n_items, popularity, emb)
    print(f"[eval] best w_content (chosen on validation) = {best_w}")

    print("\n[eval] scoring all models on TEST")
    models = {
        "Popularity (baseline)": popular,
        "Content-only": content,
        "Collaborative: cosine on playcounts (original)": collab_cos,
        "Collaborative: ALS (ours)": collab,
        "Hybrid: min-max fusion (original)": HybridRecommender(content, collab, 0.5, "minmax"),
        "Hybrid: z-score fusion": HybridRecommender(content, collab, best_w, "zscore"),
        f"Hybrid: RRF fusion (w={best_w})": HybridRecommender(content, collab, best_w, "rrf"),
        "Hybrid: RRF + MMR diversification": HybridRecommender(
            content, collab, best_w, "rrf", mmr_lambda=0.7),
    }

    results = {}
    for name, m in models.items():
        results[name] = run(m)
        print(f"  {name:<50} NDCG@10={results[name]['NDCG@10']:.4f}  "
              f"Cov={results[name]['CatalogCoverage']:.3f}")

    cols = ["NDCG@10", "Recall@10", "MAP@10", "HitRate@10", "MRR",
            "CatalogCoverage", "Novelty", "IntraListDiversity", "Personalisation"]
    df = results_to_frame(results)
    print("\n--- PROTOCOL A: item-to-item ('more like this') — reported on TEST ---")
    print(df[cols].round(4).to_string())
    df.to_csv(PATHS.metrics.with_name("metrics_item2item.csv"))

    # ---------------- Protocol B: personalised top-N ----------------
    print("\n[eval] PROTOCOL B: personalised top-N over full catalogue")
    user_factors = np.load(PATHS.user_factors)
    u_pop = UserPopularity(train_csr)
    u_als = UserALS(user_factors, item_factors)
    u_cont = UserContentProfile(emb, train_csr)

    print("  sweeping on VALIDATION")
    best_uw, best_undcg = 0.3, -1.0
    for w in (0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0):
        r = evaluate_user_model(UserHybrid(u_als, u_cont, w), val_users, val_targets,
                                val_seen_map, n_items, popularity, emb)
        print(f"    w_content={w:.2f}  NDCG@10={r['NDCG@10']:.4f}")
        if r["NDCG@10"] > best_undcg:
            best_uw, best_undcg = w, r["NDCG@10"]
    print(f"  best w_content (chosen on validation) = {best_uw}")

    user_models = {
        "Popularity (baseline)": u_pop,
        "Content taste profile": u_cont,
        "ALS (ours)": u_als,
        f"User Hybrid: ALS + content (w={best_uw})": UserHybrid(u_als, u_cont, best_uw),
    }
    print("  scoring on TEST")
    user_results = {}
    for name, m in user_models.items():
        user_results[name] = evaluate_user_model(m, users, targets, seen_map,
                                                 n_items, popularity, emb)
        print(f"    {name:<45} NDCG@10={user_results[name]['NDCG@10']:.4f}")

    udf = results_to_frame(user_results)
    print("\n--- PROTOCOL B: personalised top-N — reported on TEST ---")
    print(udf[cols].round(4).to_string())
    udf.to_csv(PATHS.metrics.with_name("metrics_personalised.csv"))

    # ---------------- Protocol C: popularity-matched sampled negatives ----------
    print("\n[eval] PROTOCOL C: ranking vs 100 popularity-matched negatives")
    print("  sweeping on VALIDATION (this protocol is the headline metric)")
    best_cw, best_cndcg = 0.5, -1.0
    for w in (0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0):
        r = evaluate_sampled(UserHybrid(u_als, u_cont, w), val_users, val_targets,
                             val_seen_map, popularity)
        print(f"    w_content={w:.2f}  NDCG@10={r['NDCG@10']:.4f}")
        if r["NDCG@10"] > best_cndcg:
            best_cw, best_cndcg = w, r["NDCG@10"]
    print(f"  best w_content (chosen on validation) = {best_cw}")
    user_models[f"User Hybrid tuned (w={best_cw})"] = UserHybrid(u_als, u_cont, best_cw)

    print("  scoring on TEST")
    sampled_results = {}
    for name, m in user_models.items():
        sampled_results[name] = evaluate_sampled(m, users, targets, seen_map, popularity)
        r = sampled_results[name]
        print(f"    {name:<45} NDCG@10={r['NDCG@10']:.4f}  "
              f"HR@10={r['HitRate@10']:.4f}  MRR={r['MRR']:.4f}")
    sdf = pd.DataFrame(sampled_results).T
    sdf.to_csv(PATHS.metrics.with_name("metrics_sampled.csv"))

    save_report({"item_to_item": results, "personalised": user_results,
                 "sampled_negatives": sampled_results},
                PATHS.metrics,
                extra={"best_w_content_item2item": best_w,
                       "best_w_content_personalised": best_uw,
                       "best_w_content_sampled": best_cw,
                       "tuning_protocol": "weights chosen on validation split; "
                                          "all reported metrics computed on the "
                                          "untouched test split",
                       "trained_on": {
                           "n_users": int(train_csr.shape[0]),
                           "n_items": int(n_items),
                           "n_interactions": int(train_csr.nnz),
                       }})
    with open(PATHS.sweep, "w") as f:
        json.dump(sweep_rows, f, indent=2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prepare", "train", "evaluate", "all"])
    ap.add_argument("--skip-als", action="store_true",
                    help="train: fit content encoder + content ANN only; skip the "
                         "from-scratch ALS fit (use for large datasets, then run "
                         "scripts/train_als_implicit.py + build_collab_ann.py)")
    args = ap.parse_args()
    stages = ["prepare", "train", "evaluate"] if args.stage == "all" else [args.stage]
    for s in stages:
        if s == "train":
            stage_train(skip_als=args.skip_als)
        else:
            globals()[f"stage_{s}"]()


if __name__ == "__main__":
    sys.exit(main())
