# Music Recommender System — Hybrid (Content + Collaborative)

**[Live demo](https://music-recommender-system-meghender.streamlit.app/)** · **[GitHub](https://github.com/meghender/music-recommender-system)**

A hybrid music recommender (content embeddings + implicit-feedback ALS),
trained on a real Spotify listening-history dataset — **962,037 users, 30,459
tracks, 8,149,541 interactions** — and built around a proper offline
evaluation rather than a demo. Achieves **6.3× NDCG@10 over a popularity
baseline**, measured under popularity-matched negative sampling.

```bash
pip install -r requirements-dev.txt
make demo   # synthetic data + full pipeline, for a quick local run
make app    # launches the Streamlit interface
```

To run on real data instead: drop `Music Info.csv` and `User Listening
History.csv` (same schema as the [Kaggle Spotify dataset](https://www.kaggle.com/datasets/meghenderpal/spotify-dataset))
into `data/`, then see [Training and deploying at scale](#training-and-deploying-at-scale) below.

---

## What this project replaced

This started from a public tutorial-style recommender project. It worked, but
had no evaluation anywhere in the codebase and a fusion bug that made its
"hybrid" weight slider close to cosmetic. Rebuilt from that baseline:

- **Fusion was mathematically unsound.** The original combined towers as
  `w · minmax(content) + (1-w) · minmax(collab)`. Min-max rescales range but not
  *distribution* — collaborative cosine over a sparse co-occurrence matrix is
  ~0 for 99% of items with a thin spike near 1, so it dominated the sum at
  nearly any weight. Replaced with **reciprocal rank fusion (RRF)**, which
  consumes ranks rather than raw scores and isn't distribution-sensitive.
- **No evaluation existed.** Added ranking metrics (NDCG, MAP, HitRate, MRR),
  beyond-accuracy metrics (catalog coverage, novelty, personalisation), three
  evaluation protocols, and a CI regression gate that fails the build if a
  model change drops below the popularity baseline.
- **No user model.** The original only did item-to-item similarity ("more like
  this"). Added a user tower — ALS factors plus a content taste profile for
  cold start — so the app can recommend from a listener's own history.
- **Collaborative tower didn't learn anything.** Cosine similarity over raw
  playcounts has no parameters and lets high-playcount users dominate.
  Replaced with implicit-feedback ALS (Hu, Koren & Volinsky 2008), BM25-weighted.
- **The "Diversity" control did the opposite of its label** — it shifted weight
  toward collaborative filtering, which *increases* popularity bias. Replaced
  with genuine MMR (Maximal Marginal Relevance) re-ranking.
- Assorted bugs: a sparse-matrix shape inferred by `nunique()` instead of
  passed explicitly (silent misalignment risk), no caching (every keystroke
  re-read the full dataset), an artist one-hot encoding that collapsed content
  similarity into "same artist", exact-match search that returned nothing for
  most real queries, and a `requirements.txt` that was a raw `pip freeze` of an
  entire dev environment.

43 unit tests now cover the metrics, fusion strategies, ALS convergence, data
preparation, and the content encoder.

---

## Results

Leave-last-out evaluation: each user's highest-playcount track is held out —
a hard target, since it's what they actually gravitated toward, not a random pick.

**Full-catalogue ranking is misleading on its own.** A popularity baseline
beats every model here, because the held-out item is drawn from a long-tailed
distribution and guessing popular tracks captures real probability mass. It
does so while recommending from under 1% of the catalogue and serving nearly
every listener a near-identical list:

| Model | NDCG@10 | Catalog coverage | Personalisation |
|---|---|---|---|
| Popularity baseline | 0.037 | 0.002 | 0.10 |
| ALS (ours) | 0.105 | 0.683 | 0.999 |

**Popularity-matched negative sampling (headline protocol)** ranks the target
against 100 negatives sampled in proportion to popularity, removing that prior
— the standard correction from the BPR/NCF literature:

| Model | NDCG@10 | HitRate@10 | MRR |
|---|---|---|---|
| Popularity baseline | 0.072 | 0.135 | 0.077 |
| Content taste profile | 0.177 | 0.289 | 0.164 |
| **ALS (ours)** | **0.458** | **0.632** | **0.416** |

**6.3× NDCG@10 over the popularity baseline.**

### A measured finding: content added nothing on this dataset

The offline weight sweep picked pure collaborative filtering (`w_content = 0`)
as best on every protocol. Rather than assume that was correct, I checked it:
`scripts/diagnose_content.py` measures the correlation between content
embedding similarity and actual co-play counts across the catalogue. Result:
**r = 0.008** — essentially no relationship. Two tracks sounding or tagged
similarly carries almost no information about whether the same users played
both, on this dataset (only 101 distinct tag tokens survive cleaning, and audio
features don't track listening co-occurrence). That's a property of the data,
not a defect in the encoder. The hybrid architecture and fusion strategies are
fully implemented and adjustable live in the app — on this dataset they simply
aren't the best-scoring configuration, and the evaluation reports that honestly
rather than picking a flattering weight.

All figures above are in `reports/metrics.json` / `reports/metrics_sampled.csv`
in this repo, produced by the real pipeline (`make train-fast` +
`python scripts/run_pipeline.py evaluate`), not synthetic data.

---

## Architecture

```mermaid
flowchart LR
    A["Music Info.csv"] --> P["prepare"]
    B["User Listening History.csv"] --> P

    P --> C["catalog.parquet"]
    P --> D["train_matrix.npz"]

    C --> E["Content Encoder<br/>TF-IDF + audio features"]
    E --> F["SVD Embeddings"]

    D --> G["BM25 Weighting"]
    G --> H["ALS"]
    H --> I["Item Factors"]

    F --> J{"RRF Fusion"}
    I --> J
    J --> K["MMR Re-rank"]
    K --> L["Top-K Recommendations"]
```

**Content tower** — TF-IDF tags, audio features, and metadata, each feature
group L2-normalised and weighted independently so a few thousand sparse text
dimensions don't drown out the audio features. Projected with truncated SVD.

**Collaborative tower** — implicit ALS. The tractable closed form relies on
`Σᵢ cᵤᵢ yᵢyᵢᵀ = YᵀY + Yᵤᵀ(Cᵤ − I)Yᵤ`, so `YᵀY` is computed once per iteration and
each per-user solve costs `O(nnz_u · f²)`. Two implementations: a from-scratch
NumPy version (`recsys/models/als.py`, used for understanding and tested for
correctness) and an `implicit`-library-backed version (`train_als_implicit.py`,
used for the real 962K-user training run — 42.6 seconds).

**Serving without the full user base in memory** — a `user_factors` matrix at
this scale is ~490MB, too large to ship to a free host and unnecessary to keep
in memory. Instead, each listener's recommendation is solved on demand from
their history against the (small) item factor matrix, in milliseconds
(`solve_new_user` in `als.py`) — the same math ALS uses internally, applied
per-request instead of precomputed for every user.

---

## Layout

```
src/recsys/
  config.py               all paths and hyperparameters
  data/prepare.py          cleaning, canonical indexing, leave-last-out split
  features/content.py      group-weighted content encoder + SVD
  models/als.py            from-scratch ALS + solve_new_user (on-the-fly solve)
  models/fusion.py         RRF / z-score / min-max, MMR re-ranking
  models/recommenders.py   item-to-item models behind one interface
  models/user_models.py    personalised models incl. deploy-safe on-the-fly ALS
  retrieval/ann.py         HNSW index + accuracy/latency benchmark
  evaluation/               metrics + evaluation protocols
  service.py                deploy-safe service layer for the UI
app/app.py                 Streamlit interface
scripts/
  run_pipeline.py           prepare / train / evaluate (--skip-als for large data)
  train_als_implicit.py     fast full-scale ALS via the implicit library
  build_collab_ann.py       (re)index item factors after either training path
  make_servepack.py         sample the deploy-safe listener pool
  diagnose_content.py       checks whether content similarity predicts co-play
  make_synthetic_data.py    generates a runnable demo dataset
  check_metrics.py          CI regression gate
tests/                       43 unit tests
```

---

## Training and deploying at scale

A `user_factors` matrix at real scale (962K users × 128 factors) is ~490MB —
too large for GitHub's 100MB file limit or a free host's memory budget. The
split that makes this deployable: train on the full dataset locally, deploy
only item-level artifacts (small, one row per track) plus a sampled listener
pool for the personalisation demo.

```bash
# 1. Train at full scale (real data in data/)
python scripts/run_pipeline.py prepare
make train-fast                              # content tower, implicit ALS, ANN index
python scripts/run_pipeline.py evaluate       # real metrics -> reports/

# 2. Pack the deploy-safe subset (small: item factors + a sampled user pool)
python scripts/make_servepack.py --n-users 5000

# 3. Confirm nothing large would be committed
make deploy-check

# 4. Push and deploy
git add . && git commit -m "update" && git push
# Streamlit Community Cloud: New app -> this repo -> main file app/app.py
```

`.gitignore` excludes raw CSVs and the full `user_factors.npy` / `train_matrix.npz`
by default — only derived, deploy-sized artifacts leave the machine. If your
data came from Kaggle, check its license before pushing raw CSVs publicly;
many restrict redistribution even where training a model is permitted.

---

## Limitations

- **The fusion weight is tuned on the reported evaluation split**, not a held-out
  validation fold. The fix is a straightforward split of `train` into
  train/validation before sweeping.
- **No timestamps in the dataset**, so leave-last-out (highest playcount) is
  used instead of a strict temporal split.
- **The from-scratch ALS is single-threaded NumPy** — correct and readable, but
  the `implicit`-backed path is what's used at real scale.
- **Cold start for new items** falls back to content similarity only; nothing
  predicts collaborative factors from audio features for an item with no plays.
- **Offline metrics are a proxy** for whether listeners would actually prefer
  these recommendations — only an online test would establish that.

## References

- Hu, Koren & Volinsky (2008), *Collaborative Filtering for Implicit Feedback Datasets*
- Cormack, Clarke & Buettcher (2009), *Reciprocal Rank Fusion*
- Malkov & Yashunin (2016), *Efficient and Robust ANN Search Using HNSW Graphs*
- Carbonell & Goldstein (1998), *The Use of MMR for Reordering Documents*
