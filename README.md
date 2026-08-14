# Music Recommender System — Hybrid (Content + Collaborative)

**[Live demo](https://music-recommender-system-meghender.streamlit.app/)** · **[GitHub](https://github.com/meghender/music-recommender-system)**

A hybrid music recommender (content embeddings + implicit-feedback ALS),
trained on a real Spotify listening-history dataset — **962,037 users, 30,459
tracks, 8,149,541 interactions** — and built around a proper offline
evaluation rather than a demo. Achieves **6.2× NDCG@10 over a popularity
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

## Results

Data is split three ways — train, validation, test — via two independent
leave-last-out passes (`train_val_test_split` in `recsys/data/prepare.py`).
Models are fit on train; the fusion weight is swept and chosen on validation;
every number below is scored on test, which the weight sweep never sees.

**Full-catalogue ranking is misleading on its own.** A popularity baseline
beats every model here, because the held-out item is drawn from a long-tailed
distribution and guessing popular tracks captures real probability mass. It
does so while recommending from under 1% of the catalogue and serving nearly
every listener a near-identical list:

| Model | NDCG@10 | Catalog coverage | Personalisation |
|---|---|---|---|
| Popularity baseline | 0.034 | 0.002 | 0.11 |
| ALS (ours) | 0.121 | 0.685 | 0.999 |

**Popularity-matched negative sampling (headline protocol)** ranks the target
against 100 negatives sampled in proportion to popularity, removing that prior
— the standard correction from the BPR/NCF literature:

| Model | NDCG@10 | HitRate@10 | MRR |
|---|---|---|---|
| Popularity baseline | 0.071 | 0.135 | 0.074 |
| Content taste profile | 0.184 | 0.300 | 0.169 |
| ALS (ours) | 0.442 | 0.617 | 0.401 |
| **Hybrid, tuned (w=0.2)** | **0.442** | **0.616** | **0.402** |

**6.2× NDCG@10 over the popularity baseline.**

### A measured finding: content contributes almost nothing on this dataset

Across all three evaluation protocols, the tuned fusion weight lands near zero
(0.0–0.2) and the hybrid's test performance is statistically indistinguishable
from ALS alone (0.442 vs 0.442 NDCG@10 on the headline protocol; ALS alone is
marginally *ahead* of the hybrid under Protocol B). Rather than assume the
content tower simply needs more tuning, I checked why directly:
`scripts/diagnose_content.py` measures the correlation between content
embedding similarity and actual co-play counts across the catalogue. Result:
**r = 0.008** — essentially no relationship. Two tracks sounding or tagged
similarly carries almost no information about whether the same users played
both, on this dataset (only 101 distinct tag tokens survive cleaning, and audio
features don't track listening co-occurrence). That's a property of the data,
not a defect in the encoder. The hybrid architecture and fusion strategies are
fully implemented and adjustable live in the app — on this dataset collaborative
filtering alone accounts for essentially all of the achievable accuracy.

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
