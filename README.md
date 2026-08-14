# Resonance — Hybrid Music Recommender

A content + collaborative hybrid recommender for music, built around an
evaluation harness rather than around a demo. Ships with an interactive
Streamlit interface, a from-scratch ALS implementation, three evaluation
protocols, ANN retrieval, and a CI gate that fails the build if the model stops
beating its baseline.

```bash
make install
make demo      # generates data, runs the full pipeline, builds artifacts
make app       # opens the interface
```

---

## Why this project was rebuilt

The first version worked, but it could not answer the only question that
matters: *does it actually recommend well?* There was no metric anywhere in the
repository. Rebuilding it around that question surfaced several substantive
problems, documented below because the reasoning is the point.

### 1. The hybrid fusion was mathematically unsound

The original combined the two towers as

```
w · minmax(content_scores) + (1 − w) · minmax(collab_scores)
```

Min–max maps both vectors onto `[0, 1]`, but it does not touch their
*distributions*. Content cosine over a dense embedding is roughly bell-shaped;
collaborative cosine over a sparse co-occurrence matrix is exactly zero for
>99% of items with a thin spike near 1. After rescaling, the collaborative
vector is ~0 almost everywhere and ~1 for a few dozen items, so it dominates the
sum at essentially any weight.

Measured on realistic score distributions (`tests/test_core.py`), at a nominal
50/50 weight:

| Fusion | Share of top-20 drawn from the collaborative tower |
|---|---|
| Min–max (original) | ~0.70 |
| Z-score | ~0.85 |
| **Reciprocal rank (RRF)** | **~0.45** |

The weight slider was largely cosmetic. RRF consumes *ranks* rather than raw
scores and is immune to the mismatch, so it is the production default.

Note that z-score is *worse* than min–max here — standardising a near-degenerate
spiky vector puts its non-zero entries many standard deviations above the mean.
That result is reproduced in the offline evaluation, which is why the obvious
fix was not the one adopted.

### 2. The "Diversity" control did the opposite of its label

The slider shifted weight toward collaborative filtering. Collaborative
filtering *increases* popularity bias, which tends to make recommendations less
varied. Genuine diversification needs Maximal Marginal Relevance re-ranking,
which trades relevance against dissimilarity to already-selected items. MMR is
now exposed as its own control.

### 3. There was no user model

Despite being described as a recommender system, the original only answered
"which songs are similar to this song?" — item-to-item similarity search. A
listener could not receive recommendations from their own history. The system
now has a user tower (ALS factors + a content taste profile for cold start).

### 4. The collaborative tower did not learn anything

Cosine over raw playcounts has no parameters, cannot generalise beyond observed
co-listens, over-weights heavy-rotation tracks, and lets a user with 900 plays
outvote thirty users with 30. Replaced by implicit-feedback ALS
(Hu, Koren & Volinsky 2008) on BM25-weighted counts.

### 5. Bugs and operational issues

- `n_tracks = row_indices.nunique()` sized the sparse matrix by the *number of
  distinct* indices rather than `max(index) + 1` — a latent misalignment bug
  that happened to be masked because every track appeared. Now passed explicitly
  and covered by a regression test.
- No `@st.cache_*` anywhere: every keystroke re-read a 50k-row CSV and several
  sparse matrices from disk.
- Search required an exact lowercase match on *both* title and artist, so most
  real queries returned nothing.
- `requirements.txt` was a `pip freeze` of a full dev environment — ~200
  packages, including Jupyter, Celery, Dask and Bokeh, to serve a Streamlit app.
- The Dockerfile used the ~1 GB `python:3.12` base, ran as root, and had no
  healthcheck.
- CI deployed to production on a push to *any* branch, configured AWS
  credentials twice, and had no linting or unit tests. Its single test slept 60
  seconds and asserted HTTP 200.
- The only test in the repository could not catch a logic error. There are now
  43 unit tests over metrics, fusion, ALS, data preparation and encoding.

---

## Results

Evaluated with leave-last-out: the user's highest-playcount track is held out,
which is a deliberately hard target.

### The evaluation problem worth knowing about

Under naive full-catalogue ranking, **a trivial popularity baseline beat every
model**, including the hybrid. This is not a bug and it is well documented in the
recommender literature: the held-out item is drawn from a long-tailed
distribution, so guessing popular items captures real probability mass.

Reporting only that number would have been misleading in both directions. Two
things resolve it:

**Beyond-accuracy metrics.** The popularity baseline achieves its score while
recommending from under 2% of the catalogue and serving nearly every listener an
identical list.

| Model | NDCG@10 | Catalog coverage | Novelty (bits) | Personalisation |
|---|---|---|---|---|
| Popularity baseline | 0.066 | **0.017** | 7.59 | **0.34** |
| ALS | 0.047 | 0.814 | 10.43 | 0.985 |
| User hybrid | 0.052 | 0.841 | 10.56 | 0.987 |

**Popularity-matched negative sampling (headline protocol).** Ranking the target
against 100 negatives sampled *in proportion to popularity* removes the
popularity prior, so the metric measures genuine personalisation. This is the
standard correction from the BPR/NCF literature.

| Model | NDCG@10 | HitRate@10 | MRR |
|---|---|---|---|
| Popularity baseline | 0.086 | 0.174 | 0.082 |
| ALS | 0.156 | 0.290 | 0.139 |
| Content taste profile | 0.309 | 0.629 | 0.230 |
| **Hybrid, tuned (w=0.8)** | **0.317** | **0.638** | **0.237** |

**3.7× NDCG@10 over the popularity baseline; 2.0× over ALS alone.**

### Ablations

Every design decision above is measured rather than asserted — the original
min–max fusion, the original cosine-on-playcounts collaborative tower, and the
z-score alternative are all kept in the harness and scored alongside the final
system (`reports/metrics_item2item.csv`).

> **These figures are from the synthetic dataset** (`make demo`), which exists so
> the repository runs without credentials for the private DVC remote. Re-run
> `make pipeline` against the real data before quoting any number.

---

## Architecture

```
Music Info.csv ─┐
                ├─► prepare ─► catalog.parquet ─┬─► content encoder ─► SVD(128) ─┐
User History ───┘              train_matrix.npz │                                ├─► RRF fusion ─► MMR ─► top-K
                                                └─► BM25 ─► ALS(128) ────────────┘
                                                                  │
                                                    ┌─────────────┴─────────────┐
                                              HNSW index                  evaluation
                                            (retrieval)              (3 protocols + gate)
```

**Content tower.** Tags (TF-IDF), audio features, and metadata. Each feature
group is L2-normalised and weighted independently — without that, ~5k sparse
text and one-hot dimensions drown out the 10 audio features that carry acoustic
similarity. One-hot encoding on `artist` was removed: it created one dimension
per artist and collapsed cosine similarity into "same artist", which is why the
original results were dominated by the seed artist. Projected to 128 dims by
truncated SVD.

**Collaborative tower.** Implicit ALS written from scratch. The tractable form
relies on the sum over all items factorising as
`Σᵢ cᵤᵢ yᵢyᵢᵀ = YᵀY + Yᵤᵀ(Cᵤ − I)Yᵤ`, so `YᵀY` is computed once per iteration
and each solve costs `O(nnz_u · f²)`. Loss decreases monotonically — asserted in
the test suite.

**Retrieval.** HNSW graph index replaces the full `cosine_similarity(v, M)` scan.
The recall cost of the approximation is measured, not assumed
(`reports/ann_benchmark.json`).

---

## Layout

```
src/recsys/
  config.py              all paths and hyperparameters
  data/prepare.py        cleaning, canonical indexing, leave-last-out split
  features/content.py    group-weighted content encoder + SVD
  models/als.py          implicit ALS from scratch, BM25 weighting,
                          + solve_new_user (on-the-fly single-user solve)
  models/fusion.py       RRF / z-score / min-max, MMR re-ranking
  models/recommenders.py item-to-item models behind one interface
  models/user_models.py  personalised models incl. OnTheFlyALS / OnTheFlyHybrid
                          (deploy-safe: no full user_factors required)
  retrieval/ann.py       HNSW index + accuracy/latency benchmark
  evaluation/metrics.py  ranking + beyond-accuracy metrics
  evaluation/evaluate.py three protocols, weight sweep
  service.py             deploy-safe service layer for the UI
app/app.py               Streamlit interface
scripts/
  run_pipeline.py         prepare / train / evaluate (--skip-als for large data)
  train_als_implicit.py   fast full-scale ALS via the `implicit` library
  build_collab_ann.py     (re)index item_factors.npy after either training path
  make_servepack.py       sample the deploy-safe listener pool + popularity vector
  make_synthetic_data.py  generate a runnable demo dataset
  check_metrics.py        CI regression gate
tests/                    43 unit tests
```

---

## Limitations

Stated plainly, because these are the first things a careful reviewer will ask.

- **The fusion weight is tuned on the reported evaluation split.** The correct
  fix is a separate validation fold carved out of train. Do this before quoting
  the tuned number as a headline result.
- **The dataset has no timestamps**, so a strict temporal split is impossible.
  Leave-last-out on highest playcount is the closest available protocol, but it
  cannot rule out that some held-out items were played *before* items in train.
- **ALS is a single-threaded NumPy implementation.** It is correct and readable,
  and fast enough at this catalogue size, but a Cython or GPU implementation
  would be needed beyond ~10⁶ items.
- **Cold start for genuinely new items** falls back to the content tower only;
  there is no side-information model that predicts collaborative factors from
  audio features. That would be the natural next step.
- **Offline metrics are a proxy.** Ranking accuracy on held-out plays does not
  establish that listeners prefer these recommendations; only an online A/B test
  would.

## Deploying at real scale (GitHub → Streamlit Community Cloud)

The training data (real Kaggle Spotify data: ~50K tracks, ~962K users, ~8-10M
interactions) does not fit inside what a free host can serve. A `user_factors`
matrix at that scale is roughly half a gigabyte on its own — far past GitHub's
100MB per-file limit and most of a free-tier host's entire memory budget.

The split that makes this deployable:

| | Where it happens | What it needs |
|---|---|---|
| **Training** | Your machine, once | Full dataset, `implicit` library, minutes |
| **Serving** | Streamlit Cloud | Item-level artifacts only (~15MB) + a sampled listener pool |

A user's recommendation is never looked up from a stored table at serve time —
it's solved on the fly from their listening history against the (small) item
factor matrix, in milliseconds (`recsys.models.als.solve_new_user`). So the app
never needs the full user base in memory, only the item catalogue.

### 1. Train at full scale (your machine, real data in `data/`)

```bash
python scripts/run_pipeline.py prepare
python scripts/run_pipeline.py train --skip-als      # content tower + its ANN index
python scripts/train_als_implicit.py                 # collaborative tower, implicit-backed
python scripts/build_collab_ann.py                    # index the collaborative tower
python scripts/run_pipeline.py evaluate               # real headline metrics
```

(`make train-fast` runs the middle three in one go.)

### 2. Pack the deploy-safe subset

```bash
python scripts/make_servepack.py --n-users 5000
```

Produces `artifacts/popularity.npy` and `data/demo_users.parquet` — everything
the app needs for personalisation without the full interaction matrix.

### 3. Check what would actually get committed

```bash
make deploy-check
```

`.gitignore` already excludes raw CSVs, `train_matrix.npz`, and the full
`user_factors.npy` — this just confirms nothing large slipped through before
you push.

### 4. Push to GitHub

```bash
git init
git add .
git commit -m "Resonance: hybrid recommender"
git branch -M main
git remote add origin https://github.com/<you>/resonance-recsys.git
git push -u origin main
```

### 5. Deploy on Streamlit Community Cloud

1. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
2. **New app** → pick the `resonance-recsys` repo, branch `main`.
3. Main file path: `app/app.py`.
4. Deploy. Streamlit Cloud reads `requirements.txt` (deliberately slim — no
   `implicit`, no `dvc`, nothing training-only), `runtime.txt` for the Python
   version, and `packages.txt` as a fallback if `hnswlib` needs to compile from
   source on their build image.
5. First boot takes a minute or two while dependencies install; after that,
   reboots from the cache are fast.

The deployed app runs from `data/catalog.parquet`, `data/demo_users.parquet`,
and everything in `artifacts/` except `user_factors.npy` / `train_matrix.npz`
— all committed, all small. The real training numbers in `reports/metrics.json`
(from the full dataset) travel with the repo and populate the Evaluation tab
exactly as they did locally.

### A licensing note

If your dataset came from Kaggle, check its license page before pushing raw
CSVs to a public repo — many Kaggle datasets restrict redistribution even
though the terms allow training models on them. This is one more reason the
raw CSVs are git-ignored by default: only derived artifacts (embeddings,
factors, aggregate popularity, a sampled and de-identified listener pool) leave
your machine.


## References
- Hu, Koren & Volinsky (2008), *Collaborative Filtering for Implicit Feedback Datasets*
- Cormack, Clarke & Buettcher (2009), *Reciprocal Rank Fusion*
- Malkov & Yashunin (2016), *Efficient and robust ANN search using HNSW graphs*
- Carbonell & Goldstein (1998), *The Use of MMR for Reordering Documents*
