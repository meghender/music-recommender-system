"""Unit tests for the recommendation logic.

The original repo's only test started the Streamlit server, slept 60 seconds and
asserted HTTP 200 — it could not catch a single logic error. These test the parts
that can actually be wrong.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from recsys.data.prepare import (
    build_index,
    clean_songs,
    leave_last_out_split,
    to_csr,
    train_val_test_split,
)
from recsys.evaluation import metrics as M
from recsys.features.content import ContentEncoder
from recsys.models.als import ALSModel, bm25_weight
from recsys.models.fusion import fuse, minmax, mmr_rerank, rrf_fuse, zscore
from recsys.models.recommenders import ContentRecommender, HybridRecommender


# ------------------------------------------------------------------ metrics
class TestMetrics:
    def test_precision_recall_basic(self):
        rec = np.array([1, 2, 3, 4, 5])
        rel = {2, 5, 9}
        assert M.precision_at_k(rec, rel, 5) == pytest.approx(2 / 5)
        assert M.recall_at_k(rec, rel, 5) == pytest.approx(2 / 3)

    def test_hit_rate(self):
        assert M.hit_rate_at_k(np.array([1, 2, 3]), {3}, 3) == 1.0
        assert M.hit_rate_at_k(np.array([1, 2, 3]), {9}, 3) == 0.0
        # target present but beyond the cutoff must not count
        assert M.hit_rate_at_k(np.array([1, 2, 3]), {3}, 2) == 0.0

    def test_ndcg_rewards_earlier_position(self):
        early = M.ndcg_at_k(np.array([7, 1, 2]), {7}, 3)
        late = M.ndcg_at_k(np.array([1, 2, 7]), {7}, 3)
        assert early > late
        assert early == pytest.approx(1.0)

    def test_ndcg_bounds(self):
        assert M.ndcg_at_k(np.array([1, 2, 3]), {9}, 3) == 0.0
        assert 0.0 <= M.ndcg_at_k(np.array([1, 2, 3]), {2}, 3) <= 1.0

    def test_average_precision_ordering(self):
        good = M.average_precision_at_k(np.array([1, 2, 9, 9]), {1, 2}, 4)
        bad = M.average_precision_at_k(np.array([9, 9, 1, 2]), {1, 2}, 4)
        assert good == pytest.approx(1.0)
        assert good > bad

    def test_reciprocal_rank(self):
        assert M.reciprocal_rank(np.array([5, 3, 1]), {3}) == pytest.approx(0.5)
        assert M.reciprocal_rank(np.array([5, 3, 1]), {99}) == 0.0

    def test_empty_relevant_set_is_safe(self):
        rec = np.array([1, 2, 3])
        assert M.recall_at_k(rec, set(), 3) == 0.0
        assert M.ndcg_at_k(rec, set(), 3) == 0.0

    def test_catalog_coverage(self):
        assert M.catalog_coverage([np.array([0, 1]), np.array([1, 2])], 10) == pytest.approx(0.3)

    def test_novelty_prefers_rare_items(self):
        pop = np.array([100.0, 1.0])
        assert M.novelty([np.array([1])], pop) > M.novelty([np.array([0])], pop)

    def test_personalisation_identical_lists_is_zero(self):
        same = [np.array([1, 2, 3])] * 5
        assert M.personalisation(same) == pytest.approx(0.0, abs=1e-6)

    def test_intra_list_diversity_of_identical_vectors_is_zero(self):
        E = np.tile(np.array([[1.0, 0.0]]), (3, 1))
        assert M.intra_list_diversity([np.array([0, 1, 2])], E) == pytest.approx(0.0, abs=1e-6)


# ------------------------------------------------------------------- fusion
class TestFusion:
    def test_zscore_standardises(self):
        z = zscore(np.array([1.0, 2.0, 3.0, 4.0]))
        assert z.mean() == pytest.approx(0.0, abs=1e-9)
        assert z.std() == pytest.approx(1.0, abs=1e-9)

    def test_constant_vector_does_not_divide_by_zero(self):
        assert np.all(zscore(np.ones(5)) == 0)
        assert np.all(minmax(np.ones(5)) == 0)

    def test_weight_extremes_recover_single_tower(self):
        a = np.array([3.0, 1.0, 2.0])
        b = np.array([1.0, 3.0, 2.0])
        assert np.argmax(fuse(a, b, 1.0, "rrf")) == 0
        assert np.argmax(fuse(a, b, 0.0, "rrf")) == 1

    def test_rrf_is_scale_invariant(self):
        """The property min-max fusion lacks: rescaling one tower must not
        change the fused ranking."""
        a = np.array([0.9, 0.5, 0.1])
        b = np.array([0.2, 0.8, 0.4])
        r1 = rrf_fuse(a, b, 0.5)
        r2 = rrf_fuse(a * 1000.0, b, 0.5)
        assert np.array_equal(np.argsort(-r1), np.argsort(-r2))

    def test_minmax_fusion_is_outlier_sensitive(self):
        """Documents the original bug. A single outlier appended to one tower
        compresses every other score toward zero and reorders the results, even
        though the relative ordering of the original items never changed."""
        a = np.array([0.9, 0.8, 0.7, 0.1])
        b = np.array([0.5, 0.55, 0.4, 0.45])
        base = np.argsort(-fuse(a, b, 0.5, "minmax"))[:4]

        a_out = np.append(a, 10.0)          # one anomalous score
        b_out = np.append(b, 0.0)
        skew = np.argsort(-fuse(a_out, b_out, 0.5, "minmax"))
        skew = np.array([i for i in skew if i < 4])

        assert not np.array_equal(base, skew), "expected min-max to reorder"

    @staticmethod
    def _realistic_towers(n=5000, seed=0):
        """Reproduce the two score distributions the hybrid actually sees:
        content cosine is dense and roughly bell-shaped; collaborative cosine over
        a sparse co-occurrence matrix is ~0 almost everywhere with a thin spike."""
        rng = np.random.default_rng(seed)
        content = np.clip(rng.normal(0.12, 0.06, n), 0, 1)
        collab = np.zeros(n)
        spike = rng.choice(n, 40, replace=False)
        collab[spike] = rng.uniform(0.55, 0.98, 40)
        return content, collab

    @staticmethod
    def _collab_domination(strategy: str, k: int = 20, seeds: int = 8) -> float:
        """Fraction of the fused top-k that comes from the collaborative tower,
        at a nominal 50/50 weight. 0.5 would be a perfect blend."""
        out = []
        for s in range(seeds):
            content, collab = TestFusion._realistic_towers(seed=s)
            collab_top = set(np.argsort(-collab)[:k].tolist())
            fused_top = set(np.argsort(-fuse(content, collab, 0.5, strategy))[:k].tolist())
            out.append(len(fused_top & collab_top) / k)
        return float(np.mean(out))

    def test_rrf_blends_better_than_minmax(self):
        """The core defect of the original hybrid: at a nominal 50/50 weight the
        sparse collaborative tower dominates the fused list, so the weight slider
        is largely cosmetic. RRF must be measurably closer to a true blend."""
        minmax_dom = self._collab_domination("minmax")
        rrf_dom = self._collab_domination("rrf")
        assert minmax_dom > 0.6, f"min-max domination {minmax_dom:.2f}"
        assert rrf_dom < minmax_dom, f"rrf {rrf_dom:.2f} vs minmax {minmax_dom:.2f}"
        assert abs(rrf_dom - 0.5) < 0.15, f"rrf should be near-balanced, got {rrf_dom:.2f}"

    def test_zscore_does_not_fix_spiky_distributions(self):
        """Documents why RRF is the production default rather than z-scoring:
        standardising a near-degenerate spiky vector puts its few non-zero entries
        many standard deviations above the mean, which makes domination *worse*.
        This mirrors the offline result where RRF outranked z-score fusion."""
        assert self._collab_domination("zscore") > self._collab_domination("rrf")

    def test_unknown_strategy_raises(self):
        with pytest.raises(ValueError):
            fuse(np.array([1.0]), np.array([1.0]), 0.5, "nope")

    def test_mmr_returns_k_unique_items(self):
        rng = np.random.default_rng(0)
        E = rng.normal(size=(50, 8))
        scores = rng.random(50)
        cands = np.arange(50)
        out = mmr_rerank(scores, E, cands, k=10, lambda_=0.7)
        assert len(out) == 10
        assert len(set(out.tolist())) == 10

    def test_mmr_increases_diversity(self):
        rng = np.random.default_rng(1)
        # two tight clusters; pure relevance should pick one cluster only
        E = np.vstack([rng.normal(0, .01, (25, 4)) + np.array([1, 0, 0, 0]),
                       rng.normal(0, .01, (25, 4)) + np.array([0, 1, 0, 0])])
        scores = np.concatenate([np.linspace(1, .9, 25), np.linspace(.5, .4, 25)])
        cands = np.arange(50)
        greedy = cands[np.argsort(-scores)][:10]
        diverse = mmr_rerank(scores, E, cands, k=10, lambda_=0.3)
        assert M.intra_list_diversity([diverse], E) > M.intra_list_diversity([greedy], E)


# ---------------------------------------------------------------------- ALS
class TestALS:
    @staticmethod
    def _toy(seed=0, n_users=60, n_items=40):
        rng = np.random.default_rng(seed)
        rows, cols, vals = [], [], []
        for u in range(n_users):
            block = u % 2                       # two disjoint taste groups
            items = rng.choice(np.arange(block * 20, block * 20 + 20), 8, replace=False)
            for i in items:
                rows.append(u)
                cols.append(i)
                vals.append(float(rng.integers(1, 10)))
        return csr_matrix((vals, (rows, cols)), shape=(n_users, n_items), dtype=np.float32)

    def test_loss_decreases_monotonically(self):
        m = ALSModel().fit(self._toy(), verbose=False)
        h = m.loss_history
        assert len(h) > 1
        assert all(h[i + 1] <= h[i] + 1e-6 for i in range(len(h) - 1)), h

    def test_factor_shapes(self):
        X = self._toy()
        m = ALSModel().fit(X, verbose=False)
        assert m.user_factors.shape == (X.shape[0], m.cfg.factors)
        assert m.item_factors.shape == (X.shape[1], m.cfg.factors)
        assert np.isfinite(m.item_factors).all()

    def test_recovers_cluster_structure(self):
        """Items in the same taste block must be more similar than across blocks."""
        m = ALSModel().fit(self._toy(), verbose=False)
        neigh, _ = m.similar_items(5, k=10)
        same_block = np.mean(neigh < 20)
        assert same_block > 0.7, f"only {same_block:.0%} of neighbours in-block"

    def test_bm25_downweights_popular_items(self):
        X = csr_matrix(np.array([[5.0, 5.0], [0.0, 5.0], [0.0, 5.0]], dtype=np.float32))
        W = bm25_weight(X).toarray()
        # column 1 appears for every user -> should be discounted vs column 0
        assert W[0, 0] > W[0, 1]

    def test_deterministic_given_seed(self):
        X = self._toy()
        a = ALSModel().fit(X, verbose=False).item_factors
        b = ALSModel().fit(X, verbose=False).item_factors
        assert np.allclose(a, b)


# --------------------------------------------------------------- data prep
class TestDataPrep:
    @staticmethod
    def _songs():
        return pd.DataFrame({
            "track_id": ["A", "A", "B", "C"],
            "name": ["  Song One ", "Song One", "TWO", "Three"],
            "artist": ["X", "X", "Y", "Z"],
            "genre": ["rock", "rock", None, "pop"],
            "tags": ["a,b", "a,b", None, "c"],
            "duration_ms": [1000, 1000, 2000, 3000],
        })

    def test_clean_dedupes_and_lowercases(self):
        out = clean_songs(self._songs())
        assert len(out) == 3
        assert out["name"].tolist() == ["song one", "two", "three"]
        assert out.loc[out["track_id"] == "B", "tags"].item() == "no_tags"
        assert out.loc[out["track_id"] == "B", "genre"].item() == "unknown"

    def test_zero_duration_rows_dropped(self):
        df = self._songs()
        df.loc[3, "duration_ms"] = 0
        assert "C" not in clean_songs(df)["track_id"].tolist()

    def test_build_index_aligns_towers(self):
        songs = clean_songs(self._songs())
        hist = pd.DataFrame({"user_id": ["u1", "u1", "u2"],
                             "track_id": ["A", "B", "A"],
                             "playcount": [3, 1, 5]})
        catalog, inter = build_index(hist, songs)
        # only shared tracks survive, and item_idx is a contiguous 0..n-1 range
        assert set(catalog["track_id"]) == {"A", "B"}
        assert catalog["item_idx"].tolist() == [0, 1]
        assert inter["item_idx"].max() < len(catalog)

    def test_to_csr_shape_is_explicit(self):
        """Regression test for the original `nunique()` shape bug: a missing
        index value must not shrink the matrix."""
        inter = pd.DataFrame({"user_idx": [0, 0], "item_idx": [0, 4], "playcount": [1.0, 2.0]})
        X = to_csr(inter, n_users=3, n_items=5)
        assert X.shape == (3, 5)

    def test_leave_last_out_holds_out_exactly_one_per_user(self):
        inter = pd.DataFrame({
            "user_idx": [0] * 6 + [1] * 6,
            "item_idx": list(range(6)) + list(range(6)),
            "playcount": [1, 2, 3, 4, 5, 9] * 2,
        })
        train, test = leave_last_out_split(inter, min_interactions=5)
        assert test.groupby("user_idx").size().eq(1).all()
        assert len(train) + len(test) == len(inter)
        # the held-out item is the highest-playcount one
        assert test["playcount"].tolist() == [9, 9]

    def test_users_below_threshold_excluded(self):
        inter = pd.DataFrame({"user_idx": [0, 0], "item_idx": [1, 2], "playcount": [1.0, 2.0]})
        train, test = leave_last_out_split(inter, min_interactions=5)
        assert len(test) == 0

    def test_no_train_test_leakage(self):
        inter = pd.DataFrame({
            "user_idx": [0] * 8, "item_idx": list(range(8)),
            "playcount": list(range(1, 9)),
        })
        train, test = leave_last_out_split(inter, min_interactions=5)
        overlap = set(map(tuple, train[["user_idx", "item_idx"]].values)) & \
                  set(map(tuple, test[["user_idx", "item_idx"]].values))
        assert not overlap

    def test_train_val_test_split_has_no_pairwise_overlap(self):
        """The tuning-leak fix: train, val, and test must not share a single
        (user, item) pair — including val vs test, which is the pair that
        actually mattered (weight selection must never see the test label)."""
        rng = np.random.default_rng(1)
        n_users = 30
        rows = []
        for u in range(n_users):
            n_items = rng.integers(8, 15)
            items = rng.choice(200, n_items, replace=False)
            for it in items:
                rows.append((u, int(it), float(rng.integers(1, 20))))
        inter = pd.DataFrame(rows, columns=["user_idx", "item_idx", "playcount"])

        train, val, test = train_val_test_split(inter, min_interactions=8)

        def pairs(df):
            return set(map(tuple, df[["user_idx", "item_idx"]].values))

        assert not (pairs(train) & pairs(val))
        assert not (pairs(train) & pairs(test))
        assert not (pairs(val) & pairs(test)), "val and test overlap — this is the leak"

    def test_train_val_test_split_holds_out_exactly_one_each(self):
        inter = pd.DataFrame({
            "user_idx": [0] * 8 + [1] * 8,
            "item_idx": (list(range(8)) + list(range(8))),
            "playcount": ([1, 2, 3, 4, 5, 6, 7, 20] * 2),
        })
        train, val, test = train_val_test_split(inter, min_interactions=8)
        assert test.groupby("user_idx").size().eq(1).all()
        assert val.groupby("user_idx").size().eq(1).all()
        # the single highest playcount (20) must land in test, never in val/train
        assert test["playcount"].tolist() == [20, 20]
        assert 20 not in val["playcount"].tolist()
        assert 20 not in train["playcount"].tolist()


# ------------------------------------------------------------------ encoder
class TestContentEncoder:
    @staticmethod
    def _df(n=40):
        rng = np.random.default_rng(0)
        return pd.DataFrame({
            "tags": ["rock guitar" if i % 2 else "jazz brass" for i in range(n)],
            "key": rng.integers(0, 12, n),
            "time_signature": rng.choice([3, 4], n),
            "artist": [f"a{i % 5}" for i in range(n)],
            "year": rng.integers(1990, 2020, n),
            "duration_ms": rng.integers(100000, 300000, n),
            "loudness": rng.normal(-8, 3, n),
            "tempo": rng.normal(120, 20, n),
            **{c: rng.random(n) for c in
               ["danceability", "energy", "speechiness", "acousticness",
                "instrumentalness", "liveness", "valence"]},
        })

    def test_output_is_l2_normalised(self):
        E = ContentEncoder().fit_transform(self._df())
        assert np.allclose(np.linalg.norm(E, axis=1), 1.0, atol=1e-5)

    def test_transform_matches_fit_transform(self):
        df = self._df()
        enc = ContentEncoder()
        A = enc.fit_transform(df)
        B = enc.transform(df)
        assert np.allclose(A, B, atol=1e-5)

    def test_no_nans(self):
        assert np.isfinite(ContentEncoder().fit_transform(self._df())).all()

    def test_similar_tags_are_closer(self):
        df = self._df(40)
        E = ContentEncoder().fit_transform(df)
        rec = ContentRecommender(E)
        neigh, _ = rec.similar_items(0, k=8)          # index 0 has "jazz brass"
        same_tag = np.mean([df["tags"].iloc[i] == df["tags"].iloc[0] for i in neigh])
        assert same_tag > 0.5


# ---------------------------------------------------------------- pipeline
class TestRecommenderContract:
    def test_seed_item_never_recommended(self):
        rng = np.random.default_rng(0)
        rec = ContentRecommender(rng.normal(size=(60, 8)))
        for seed in (0, 17, 59):
            assert seed not in rec.similar_items(seed, k=10)[0]

    def test_excluded_items_never_recommended(self):
        rng = np.random.default_rng(0)
        rec = ContentRecommender(rng.normal(size=(60, 8)))
        exclude = np.array([1, 2, 3, 4, 5])
        out, _ = rec.similar_items(0, k=10, exclude=exclude)
        assert not set(out.tolist()) & set(exclude.tolist())

    def test_scores_are_descending(self):
        rng = np.random.default_rng(0)
        rec = ContentRecommender(rng.normal(size=(60, 8)))
        _, s = rec.similar_items(0, k=10)
        assert np.all(np.diff(s) <= 1e-9)

    def test_returns_exactly_k(self):
        rng = np.random.default_rng(0)
        rec = ContentRecommender(rng.normal(size=(60, 8)))
        for k in (1, 5, 20):
            assert len(rec.similar_items(0, k=k)[0]) == k

    def test_hybrid_respects_contract(self):
        rng = np.random.default_rng(0)
        c = ContentRecommender(rng.normal(size=(60, 8)))
        b = ContentRecommender(rng.normal(size=(60, 8)))
        h = HybridRecommender(c, b, 0.5, "rrf")
        out, _ = h.similar_items(3, k=10, exclude=np.array([1, 2]))
        assert len(out) == 10 and 3 not in out and not set(out.tolist()) & {1, 2}

    def test_hybrid_with_mmr_returns_k(self):
        rng = np.random.default_rng(0)
        c = ContentRecommender(rng.normal(size=(200, 8)))
        b = ContentRecommender(rng.normal(size=(200, 8)))
        h = HybridRecommender(c, b, 0.5, "rrf", mmr_lambda=0.7)
        out, _ = h.similar_items(3, k=10)
        assert len(out) == 10 and 3 not in out
