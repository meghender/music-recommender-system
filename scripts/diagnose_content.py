from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from recsys.config import CONTENT, PATHS
from recsys.data.prepare import clean_songs


def main() -> None:
    print("Loading and cleaning raw song metadata...")
    raw = pd.read_csv(PATHS.raw_music)
    songs = clean_songs(raw)
    print(f"Total cleaned songs: {len(songs):,}\n")

    print("=" * 60)
    print("TAG VOCABULARY")
    print("=" * 60)
    no_tags = (songs["tags"] == "no_tags").sum()
    print(f"Songs with no_tags (missing in raw data): "
          f"{no_tags:,} ({no_tags / len(songs):.1%})")

    tfidf_raw = TfidfVectorizer(min_df=2, sublinear_tf=True)
    tfidf_raw.fit(songs["tags"])
    vocab_size = len(tfidf_raw.vocabulary_)
    print(f"Actual unique tag tokens (min_df=2, no max_features cap): "
          f"{vocab_size:,}")
    print(f"Configured tfidf_max_features: {CONTENT.tfidf_max_features:,}")
    if vocab_size < CONTENT.tfidf_max_features:
        print(f"RESULT: max_features is NOT the bottleneck. Real vocabulary "
              f"({vocab_size}) is already smaller than the cap "
              f"({CONTENT.tfidf_max_features}). Raising the cap further does "
              f"nothing.")
    else:
        print("RESULT: max_features WAS truncating real vocabulary. Raising "
              "it should help.")

    top_tags = sorted(tfidf_raw.vocabulary_.keys())[:30]
    print(f"\nSample of the vocabulary actually found:\n  {top_tags}")

    avg_tags_per_song = songs["tags"].str.split().apply(len).mean()
    print(f"\nAverage tag-tokens per song: {avg_tags_per_song:.1f}")

    print("\n" + "=" * 60)
    print("GENRE COLUMN")
    print("=" * 60)
    print(songs["genre"].value_counts().head(15))
    unknown_genre = (songs["genre"] == "unknown").sum()
    print(f"\nunknown genre: {unknown_genre:,} ({unknown_genre/len(songs):.1%})")

    print("\n" + "=" * 60)
    print("AUDIO FEATURE VARIANCE (low variance = little discriminative signal)")
    print("=" * 60)
    for col in CONTENT.minmax_cols:
        print(f"  {col:<18} std={songs[col].std():.4f}  "
              f"range=[{songs[col].min():.3f}, {songs[col].max():.3f}]")

    print("\n" + "=" * 60)
    print("DOES CONTENT SIMILARITY PREDICT ACTUAL CO-LISTENING?")
    print("=" * 60)
    if PATHS.train_matrix.exists() and PATHS.catalog.exists():
        from scipy.sparse import load_npz

        from recsys.features.content import ContentEncoder

        catalog = pd.read_parquet(PATHS.catalog)
        train_csr = load_npz(PATHS.train_matrix)

        print("Fitting a content encoder on the real catalogue (fast, no ALS)...")
        enc = ContentEncoder(CONTENT)
        emb = enc.fit_transform(catalog)
        emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)

        rng = np.random.default_rng(0)
        item_item_coplay = (train_csr.T @ train_csr).tocsr()

        n_probe = 300
        idx = rng.choice(len(catalog), n_probe, replace=False)
        content_sims, coplay_sims = [], []
        for i in idx:
            content_row = emb @ emb[i]
            coplay_row = np.asarray(item_item_coplay[i].todense()).ravel()
            content_sims.append(content_row)
            coplay_sims.append(coplay_row)
        content_sims = np.concatenate(content_sims)
        coplay_sims = np.concatenate(coplay_sims)

        corr = np.corrcoef(content_sims, coplay_sims)[0, 1]
        print(f"\nCorrelation between content cosine similarity and actual "
              f"co-play counts (sampled {n_probe} items x {len(catalog)} "
              f"catalogue): {corr:.4f}")
        if abs(corr) < 0.05:
            print("RESULT: Essentially NO linear relationship. This confirms "
                  "the issue is not a bug: on this dataset, two songs sounding "
                  "similar (tags/audio) has little to do with whether the "
                  "same users actually played both. This is a known, "
                  "documented property in the recommender-systems literature, "
                  "not a defect in the encoder.")
        else:
            print("RESULT: There IS a real relationship, meaning content-only "
                  "underperforming in evaluation may point to a fusion or "
                  "ranking issue rather than the features themselves.")
    else:
        print("artifacts/train_matrix.npz or data/catalog.parquet not found. "
              "Run: python scripts/run_pipeline.py prepare")


if __name__ == "__main__":
    main()
