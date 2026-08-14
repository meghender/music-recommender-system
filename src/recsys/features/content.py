"""Content tower: song metadata + audio features -> dense embedding.

Changes from the original `content_based_filtering.py`:

* **Feature-group weighting.** The original concatenated ~5k sparse TF-IDF and
  one-hot dimensions with 10 scaled audio features and took a raw cosine. In that
  space the audio features contribute a vanishing fraction of the norm, so
  "content similarity" was in practice almost entirely tag/artist string overlap.
  Each group is now L2-normalised independently and scaled by an explicit weight.
* **One-hot on `artist` removed.** It created one dimension per artist, which makes
  cosine similarity collapse to "same artist" and is the main reason the original
  recommendations were dominated by the seed artist. Replaced by frequency
  encoding, which keeps artist popularity as a signal without the identity leak.
* **SVD projection to 128 dims.** Turns a 5k-dim sparse matrix into something an
  ANN index can serve in sub-millisecond time, and denoises the tag space.
"""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    StandardScaler,
    normalize,
)

from ..config import CONTENT, ContentConfig


class ContentEncoder:
    """Fit/transform songs -> dense L2-normalised embeddings."""

    def __init__(self, cfg: ContentConfig = CONTENT):
        self.cfg = cfg
        self.tfidf: TfidfVectorizer | None = None
        self.ohe: OneHotEncoder | None = None
        self.std: StandardScaler | None = None
        self.mm: MinMaxScaler | None = None
        self.freq_maps: dict[str, dict] = {}
        self.svd: TruncatedSVD | None = None

    # ---------------- internals ----------------
    def _blocks(self, df: pd.DataFrame, fit: bool) -> list[sparse.csr_matrix]:
        c = self.cfg
        blocks: list[sparse.csr_matrix] = []

        # tags -> tf-idf
        text = df[c.tag_col].fillna("no_tags").astype(str)
        if fit:
            self.tfidf = TfidfVectorizer(max_features=c.tfidf_max_features,
                                         sublinear_tf=True, min_df=2)
            m = self.tfidf.fit_transform(text)
        else:
            m = self.tfidf.transform(text)
        blocks.append(normalize(m) * c.group_weights["tfidf"])

        # low-cardinality categoricals -> one-hot
        cat = df[list(c.ohe_cols)].astype(str)
        if fit:
            self.ohe = OneHotEncoder(handle_unknown="ignore")
            m = self.ohe.fit_transform(cat)
        else:
            m = self.ohe.transform(cat)
        blocks.append(normalize(m) * c.group_weights["ohe"])

        # high-cardinality categoricals -> frequency encoding
        freq_cols = []
        for col in c.count_cols:
            s = df[col].astype(str)
            if fit:
                self.freq_maps[col] = (s.value_counts(normalize=True)).to_dict()
            freq_cols.append(s.map(self.freq_maps[col]).fillna(0.0).values)
        m = sparse.csr_matrix(np.vstack(freq_cols).T.astype(np.float32))
        blocks.append(normalize(m) * c.group_weights["count"])

        # continuous
        if fit:
            self.std = StandardScaler()
            m = self.std.fit_transform(df[list(c.standard_cols)].astype(float))
        else:
            m = self.std.transform(df[list(c.standard_cols)].astype(float))
        blocks.append(normalize(sparse.csr_matrix(m.astype(np.float32)))
                      * c.group_weights["standard"])

        # bounded [0,1] audio features
        if fit:
            self.mm = MinMaxScaler()
            m = self.mm.fit_transform(df[list(c.minmax_cols)].astype(float))
        else:
            m = self.mm.transform(df[list(c.minmax_cols)].astype(float))
        blocks.append(normalize(sparse.csr_matrix(m.astype(np.float32)))
                      * c.group_weights["minmax"])

        return blocks

    # ---------------- public ----------------
    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        X = sparse.hstack(self._blocks(df, fit=True)).tocsr()
        n_comp = min(self.cfg.svd_components, min(X.shape) - 1)
        self.svd = TruncatedSVD(n_components=n_comp, random_state=42)
        Z = self.svd.fit_transform(X)
        return normalize(Z).astype(np.float32)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        X = sparse.hstack(self._blocks(df, fit=False)).tocsr()
        return normalize(self.svd.transform(X)).astype(np.float32)

    def save(self, path) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path) -> ContentEncoder:
        return joblib.load(path)


def feature_contributions(df: pd.DataFrame, seed_idx: int, cand_idx: int) -> dict[str, float]:
    """Per-audio-feature closeness between two songs, for the UI's explainability
    panel. Returns values in [0, 1] where 1 means identical on that feature."""
    feats = list(CONTENT.minmax_cols)
    a, b = df.iloc[seed_idx], df.iloc[cand_idx]
    out = {}
    for f in feats:
        lo, hi = df[f].min(), df[f].max()
        rng = (hi - lo) or 1.0
        out[f] = float(1.0 - abs(a[f] - b[f]) / rng)
    return out
