"""Generate a synthetic dataset with the same schema as the real one.

Why this exists: the real CSVs live behind a private S3 DVC remote, so a
reviewer cloning the repo cannot run anything. This generator produces a
structurally identical dataset with realistic properties (latent taste clusters,
Zipfian popularity, power-law user activity) so `make all` works out of the box
and CI can run the full pipeline on every push.

Usage:
    python scripts/make_synthetic_data.py --n-songs 4000 --n-users 3000
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from recsys.config import PATHS

GENRES = ["rock", "pop", "electronic", "hip hop", "jazz", "metal",
          "folk", "classical", "rnb", "indie"]
TAG_POOL = {
    "rock": ["rock", "guitar", "classic rock", "alternative", "loud"],
    "pop": ["pop", "catchy", "chart", "vocal", "upbeat"],
    "electronic": ["electronic", "synth", "dance", "edm", "club"],
    "hip hop": ["hip hop", "rap", "beats", "urban", "flow"],
    "jazz": ["jazz", "smooth", "improv", "brass", "swing"],
    "metal": ["metal", "heavy", "aggressive", "double bass", "riff"],
    "folk": ["folk", "acoustic", "singer songwriter", "storytelling", "banjo"],
    "classical": ["classical", "orchestral", "piano", "strings", "baroque"],
    "rnb": ["rnb", "soul", "groove", "smooth", "vocal"],
    "indie": ["indie", "lo fi", "bedroom", "alternative", "dreamy"],
}


def make_songs(n_songs: int, rng: np.random.Generator) -> pd.DataFrame:
    genre_idx = rng.integers(0, len(GENRES), n_songs)
    genres = [GENRES[i] for i in genre_idx]

    # per-genre centroids in audio-feature space -> real cluster structure
    centres = rng.random((len(GENRES), 7))
    base = centres[genre_idx] + rng.normal(0, 0.09, (n_songs, 7))
    base = np.clip(base, 0, 1)

    n_artists = max(20, n_songs // 12)
    artist_ids = rng.integers(0, n_artists, n_songs)

    tags = []
    for g in genres:
        pool = TAG_POOL[g]
        tags.append(" ".join(rng.choice(pool, size=rng.integers(2, 5), replace=False)))

    return pd.DataFrame({
        "track_id": [f"TR{i:07d}" for i in range(n_songs)],
        "name": [f"song {i}" for i in range(n_songs)],
        "artist": [f"artist {a}" for a in artist_ids],
        "spotify_id": [f"SP{i:07d}" for i in range(n_songs)],
        "spotify_preview_url": ["" for _ in range(n_songs)],
        "genre": genres,
        "tags": tags,
        "year": rng.integers(1970, 2024, n_songs),
        "duration_ms": rng.integers(90_000, 420_000, n_songs),
        "danceability": base[:, 0],
        "energy": base[:, 1],
        "key": rng.integers(0, 12, n_songs),
        "loudness": rng.normal(-8, 4, n_songs),
        "mode": rng.integers(0, 2, n_songs),
        "speechiness": base[:, 2] * 0.5,
        "acousticness": base[:, 3],
        "instrumentalness": base[:, 4],
        "liveness": base[:, 5] * 0.6,
        "valence": base[:, 6],
        "tempo": rng.normal(120, 28, n_songs).clip(50, 220),
        "time_signature": rng.choice([3, 4, 5], n_songs, p=[0.12, 0.83, 0.05]),
        "_genre_idx": genre_idx,
    })


def make_history(songs: pd.DataFrame, n_users: int, rng: np.random.Generator) -> pd.DataFrame:
    n_songs = len(songs)
    genre_idx = songs["_genre_idx"].to_numpy()

    # Zipfian item popularity — a few tracks dominate, as in real listening data
    pop = 1.0 / (np.arange(1, n_songs + 1) ** 0.9)
    rng.shuffle(pop)

    track_ids = songs["track_id"].to_numpy()
    rows = []
    for u in range(n_users):
        # each user has 1-2 preferred genres, plus an idiosyncratic per-track
        # affinity so that two fans of the same genre still differ
        favs = rng.choice(len(GENRES), size=rng.integers(1, 3), replace=False)
        genre_aff = np.where(np.isin(genre_idx, favs), 6.0, 0.35)
        personal = rng.lognormal(0.0, 0.7, n_songs)      # individual taste noise
        p = pop * genre_aff
        p /= p.sum()

        n_tracks = int(np.clip(rng.pareto(1.6) * 12 + 6, 6, 160))
        picks = rng.choice(n_songs, size=min(n_tracks, n_songs), replace=False, p=p)

        # Playcount is driven by *affinity*, not by global popularity. This is the
        # property that makes the held-out top track a taste signal rather than a
        # restatement of the popularity prior; without it a popularity baseline is
        # unbeatable by construction and the evaluation measures nothing.
        base = rng.pareto(2.0, len(picks)) * 3.0 + 1.0
        counts = np.ceil(base * genre_aff[picks] * personal[picks]).astype(int)
        for it, c in zip(picks, counts, strict=False):
            rows.append((f"USER{u:06d}", track_ids[it], int(c)))

    return pd.DataFrame(rows, columns=["user_id", "track_id", "playcount"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-songs", type=int, default=4000)
    ap.add_argument("--n-users", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    songs = make_songs(args.n_songs, rng)
    history = make_history(songs, args.n_users, rng)

    songs.drop(columns=["_genre_idx"]).to_csv(PATHS.raw_music, index=False)
    history.to_csv(PATHS.raw_history, index=False)

    print(f"Wrote {len(songs):,} songs   -> {PATHS.raw_music}")
    print(f"Wrote {len(history):,} plays -> {PATHS.raw_history}")
    print(f"      {history['user_id'].nunique():,} users, "
          f"density {len(history) / (history['user_id'].nunique() * len(songs)):.4%}")


if __name__ == "__main__":
    main()
