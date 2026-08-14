"""Central configuration. All paths and hyperparameters live here, not scattered
across module-level constants in a dozen files."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
ARTIFACTS = ROOT / "artifacts"
REPORTS = ROOT / "reports"

for _d in (DATA, ARTIFACTS, REPORTS):
    _d.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class Paths:
    raw_music: Path = DATA / "Music Info.csv"
    raw_history: Path = DATA / "User Listening History.csv"

    clean_songs: Path = DATA / "songs_clean.parquet"
    catalog: Path = DATA / "catalog.parquet"          # songs present in interaction data
    interactions: Path = DATA / "interactions.parquet"  # user_idx, item_idx, playcount

    content_matrix: Path = ARTIFACTS / "content_matrix.npz"
    content_transformer: Path = ARTIFACTS / "content_transformer.joblib"
    item_factors: Path = ARTIFACTS / "item_factors.npy"
    user_factors: Path = ARTIFACTS / "user_factors.npy"
    ann_content: Path = ARTIFACTS / "ann_content.bin"
    ann_collab: Path = ARTIFACTS / "ann_collab.bin"

    # Deploy-safe artifacts (small, per-item / sampled — see scripts/make_servepack.py).
    # A full `user_factors.npy` at real scale is roughly one float32 per
    # (user, factor) pair; for hundreds of thousands of users that is hundreds
    # of megabytes, too large for a free-tier host and unnecessary for serving,
    # since any user's vector can be solved on the fly from their history and
    # the (small) item factor matrix. See recsys.models.als.solve_new_user.
    popularity: Path = ARTIFACTS / "popularity.npy"
    demo_users: Path = DATA / "demo_users.parquet"

    train_matrix: Path = ARTIFACTS / "train_matrix.npz"
    val_holdout: Path = ARTIFACTS / "val_holdout.parquet"
    test_holdout: Path = ARTIFACTS / "test_holdout.parquet"

    metrics: Path = REPORTS / "metrics.json"
    sweep: Path = REPORTS / "alpha_sweep.json"


@dataclass(frozen=True)
class ContentConfig:
    """Feature groups for the content tower."""
    tfidf_max_features: int = 2000
    # Bumped from 256: measured on the real Kaggle dataset, whose `tags` column
    # carries far richer vocabulary (e.g. "alternative_rock", "00s", genre
    # sub-splits) than the synthetic demo data. At 256 features the content
    # tower was starved of vocabulary and scored below the popularity baseline
    # (NDCG@10 0.0115) — most of the real tag signal was being discarded before
    # it ever reached the encoder. See README, "Content tower tuning".
    svd_components: int = 192          # raised alongside max_features so the
                                        # SVD projection has enough capacity to
                                        # represent the larger vocabulary
    tag_col: str = "tags"
    ohe_cols: tuple = ("key", "time_signature")
    count_cols: tuple = ("artist", "year")
    standard_cols: tuple = ("duration_ms", "loudness", "tempo")
    minmax_cols: tuple = (
        "danceability", "energy", "speechiness",
        "acousticness", "instrumentalness", "liveness", "valence",
    )
    # Feature-group weights: without these, 5k sparse TF-IDF/OHE dims drown out
    # the 10 audio features that actually carry acoustic similarity.
    group_weights: dict = field(default_factory=lambda: {
        "tfidf": 1.0, "ohe": 0.3, "count": 0.5, "standard": 1.0, "minmax": 1.5,
    })


@dataclass(frozen=True)
class ALSConfig:
    """Implicit-feedback ALS (Hu, Koren & Volinsky 2008)."""
    factors: int = 128
    regularization: float = 0.05
    alpha: float = 40.0        # confidence scaling c_ui = 1 + alpha * r_ui
    iterations: int = 15
    use_bm25: bool = True      # BM25-weight playcounts before fitting
    bm25_k1: float = 100.0
    bm25_b: float = 0.8
    seed: int = 42


@dataclass(frozen=True)
class EvalConfig:
    k_values: tuple = (5, 10, 20)
    primary_k: int = 10
    min_user_interactions: int = 5
    n_eval_users: int = 5000   # sample for tractable evaluation
    alpha_grid: tuple = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
    seed: int = 42


@dataclass(frozen=True)
class ANNConfig:
    M: int = 48
    ef_construction: int = 400
    ef_search: int = 256
    space: str = "cosine"


PATHS = Paths()
CONTENT = ContentConfig()
ALS = ALSConfig()
EVAL = EvalConfig()
ANN = ANNConfig()
