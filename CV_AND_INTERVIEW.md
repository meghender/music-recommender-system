# CV & Interview Material

**Live demo:** https://music-recommender-system-meghender.streamlit.app/
**GitHub:** https://github.com/meghender/music-recommender-system

---

## CV entry

Numbers below are the real, final trained results — 962,037 users, 30,459
tracks, 8.1M interactions — not placeholders.

### Three lines (recommended)

> **Music Recommender System — Hybrid (Content + Collaborative)** · [github](https://github.com/meghender/music-recommender-system) · [live demo](https://music-recommender-system-meghender.streamlit.app/)
> `Python · scikit-learn · implicit (ALS) · NumPy/SciPy · HNSW · Streamlit · Docker · GitHub Actions`
>
> - Built a hybrid music recommender trained on a real 962K-user, 30K-track,
>   8.1M-interaction dataset; implicit-feedback ALS (BM25-weighted) achieves
>   **6.3× NDCG@10 over a popularity baseline** under popularity-matched
>   negative sampling — the debiased protocol used because naive leave-one-out
>   evaluation is known to favour popularity.
> - Diagnosed that the original min–max score fusion let the sparse
>   collaborative tower dominate ~70% of results at a nominal 50/50 weight;
>   replaced it with rank-based fusion (RRF).
> - Measured, rather than assumed, that content similarity had near-zero
>   correlation (r = 0.008) with actual co-listening on the real data — an
>   honest negative result the evaluation surfaces instead of tuning away.
> - Built the evaluation the original project lacked (3 protocols, 9 ranking
>   and beyond-accuracy metrics) and wired a regression gate into CI that fails
>   the build if the model drops below its baseline.
> - Designed for scale without shipping the full model: a user-factor matrix at
>   this size is ~490MB, so the deployed app solves each listener's
>   recommendation on demand from their history (milliseconds) instead of
>   holding every user's vector in memory.

### Two lines (space-constrained)

> - Hybrid music recommender (implicit ALS + content embeddings, RRF fusion)
>   trained on 962K real users / 8.1M interactions. **6.3× NDCG@10 over a
>   popularity baseline**, verified under popularity-matched negative sampling.
> - Built the missing evaluation harness, a CI regression gate, and a deploy
>   architecture that serves personalisation on demand instead of shipping a
>   490MB user-factor matrix. Live: music-recommender-system-meghender.streamlit.app

---

## Status check

1. ✅ Trained on the real dataset — 962,037 users, 30,459 tracks, 8.1M
   interactions. Numbers are in `reports/metrics.json` in the repo.
2. ⚠️ **The fusion weight is tuned on the same split it's reported on** — not a
   separate validation fold. Worth fixing if there's time before an interview,
   though the headline ALS number doesn't depend on that sweep since content
   ended up at weight 0 regardless.
3. ✅ Deployed, live URL is on the CV.
4. ✅ Scale numbers are real, not placeholders.

---

## The question you will be asked

Interviewers at this level don't ask "what did you build?" They ask **"how do
you know it works?"** and probe whatever answer comes back.

**Lead with the finding, not the architecture.** The interesting part of this
project isn't that a hybrid recommender got built — it's that a model was
found losing to a trivial baseline, and the reason was tracked down:

> "My first honest evaluation showed a popularity baseline beating my model on
> full-catalogue NDCG. That's a known artefact of leave-one-out evaluation —
> the held-out item comes from a long-tailed distribution, so guessing popular
> items captures real probability mass. I added popularity-matched negative
> sampling, which removes that prior, and ALS came out 6.3× ahead. I also found
> the weight sweep kept picking pure collaborative filtering over the hybrid —
> instead of assuming a bug, I measured the correlation between content
> similarity and actual co-play counts directly. It was 0.008, essentially
> zero. On this dataset, audio and tag similarity just don't predict what gets
> listened to together — a checked finding, not an assumption."

That answer shows the thing actually being screened for: telling the
difference between a metric and a result, and checking surprising outcomes
instead of rationalising them.

### Likely follow-ups

| Question | Where the answer lives |
|---|---|
| Why ALS and not just cosine similarity? | No parameters, no generalisation beyond observed co-listens, power users dominate. `src/recsys/models/als.py` docstring. |
| Walk me through the ALS update. | `Σᵢ cᵤᵢ yᵢyᵢᵀ = YᵀY + Yᵤᵀ(Cᵤ−I)Yᵤ` — that's why it's `O(nnz_u·f²)` per user, not `O(n_items·f²)`. Be able to derive this on a whiteboard. |
| How do you know your ALS is correct? | Loss decreases monotonically (asserted in tests) and recovers planted cluster structure on synthetic data. The `implicit`-backed real run converged in 42.6s on 962K users. |
| Why did content add nothing on the real data? | Measured — `scripts/diagnose_content.py` computes the correlation between content similarity and actual co-play counts (r=0.008). Only 101 distinct tag tokens survive cleaning on this dataset. |
| Why RRF over min–max/z-score fusion? | Min–max let the sparse collaborative tower dominate regardless of the nominal weight; z-score made it worse by amplifying the spike. RRF consumes ranks, not raw scores, and isn't distribution-sensitive. |
| How did you handle 962K users without shipping the full model? | `solve_new_user` — the same closed-form ALS solve used in training, applied to one user's history on demand. Item factors (small, one row per track) are shipped; user factors (~490MB at this scale) are not. `recsys/models/als.py`. |
| What are its weaknesses? | The Limitations section in the README — five points, have all ready. |

### Own the weaknesses out loud

Volunteering "offline metrics are a proxy — only an online test would confirm
listeners prefer these recommendations" reads as more senior than claiming the
project simply works.

### If asked whether this started from a tutorial

Answer plainly and pivot to the changes: "The scaffolding followed a public
project. The ML was substantially rebuilt — the fusion was mathematically
unsound, there was no evaluation, no user model, and the collaborative tower
didn't learn anything. Here's what changed and how it was measured." Every
change is documented and measured in the README, which is what makes this
answer hold up under follow-up questions.

---

## Demo order (about 90 seconds)

Don't start with the code.

1. **Evaluation tab first** — lead with the baseline comparison chart. Inverts
   the usual order and signals evaluation-first thinking immediately.
2. **Discover tab** — search a track, show the mix ribbons (colour encodes
   which tower drove each result). Toggle fusion from RRF to min–max in the
   sidebar and watch results shift toward the collaborative tower — the
   original bug, live.
3. **"For a listener"** — the user model. One line: "the original could only
   answer what's similar to this song — no user model at all."
4. **`make test`** — ten seconds. 43 tests, and a CI gate that fails the build
   if the model regresses below its baseline.

---

## Honest assessment

This is a genuinely strong portfolio project — the ML content is the strongest
part of it, and the evaluation work (three protocols, a measured negative
result, a CI regression gate) is above what's typical at this level.

Two things worth holding onto. Being able to defend every line under
questioning depends on the ALS derivation and the fusion argument being
genuinely understood, not memorised — `als.py` and `fusion.py` are commented
for exactly that, worth reading closely before an interview. And no single
project decides a placement outcome; this is one strong signal alongside
fundamentals and how the interview itself is handled.
