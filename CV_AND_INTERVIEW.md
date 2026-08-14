# CV & Interview Material

## The CV entry

Pick **one** version. Bullets are ordered so the strongest claim survives a
six-second scan.

### Version A — three lines (recommended for a placement CV)

> **Resonance — Hybrid Music Recommender System** · [github] · [live demo]
> `Python · scikit-learn · NumPy/SciPy · HNSW · Streamlit · Docker · DVC · GitHub Actions`
>
> - Built a two-tower music recommender over ~50K tracks and ~1M listening
>   events, implementing implicit-feedback ALS from scratch (NumPy) with BM25
>   confidence weighting; **3.7× NDCG@10 over a popularity baseline** under
>   popularity-matched negative sampling.
> - Diagnosed that the existing min–max score fusion let the sparse
>   collaborative tower dominate ~70% of results at a nominal 50/50 weight;
>   replaced it with rank-based fusion (RRF) and tuned the weight offline,
>   **+X% NDCG@10** over the original fusion.
> - Built the evaluation the project lacked — 3 protocols, 9 ranking and
>   beyond-accuracy metrics, ablations against every prior design choice — and
>   wired it into CI as a **regression gate that fails the build** if the model
>   stops clearing its baseline.

### Version B — two lines (space-constrained)

> - Two-tower hybrid music recommender: implicit ALS written from scratch +
>   group-weighted content embeddings, fused by reciprocal-rank fusion and
>   served over an HNSW index. **3.7× NDCG@10 over a popularity baseline.**
> - Designed the offline evaluation (leave-last-out, popularity-matched negative
>   sampling, coverage/novelty/personalisation) and shipped it as a CI
>   regression gate; 43 unit tests, containerised, deployed on AWS.

**Fill in the X.** Run `make pipeline` on the real data and read
`reports/metrics_item2item.csv` — compare `Hybrid: min-max fusion (original)`
against the tuned RRF row. Never ship a placeholder.

---

## Before you submit — non-negotiable

1. **Re-run everything on the real dataset.** Every number in the repo right now
   comes from `make demo` synthetic data. Quoting synthetic figures as real
   results is the single fastest way to lose an offer if anyone checks.
2. **Fix the tuning leak.** The fusion weight is currently tuned on the same
   split that gets reported. Carve a validation fold out of train, tune there,
   report on test. It's a 20-line change and it's the first thing a careful
   evaluator will catch.
3. **Deploy it and put the live URL on the CV.** A working link is worth more
   than any bullet. Streamlit Community Cloud is free and takes ten minutes;
   your existing ECR/CodeDeploy path also works.
4. **Update the scale numbers.** "~50K tracks / ~1M events" above is a
   placeholder — use your actual dataset size.

---

## The question you will be asked, and how to answer it

Interviewers at this level do not ask "what did you build?" They ask **"how do
you know it works?"** and then probe whatever you answer.

**Lead with the finding, not the architecture.** The most interesting thing in
this project is not that you built a hybrid recommender — thousands of people
have. It is that *you found your model losing to a trivial baseline and worked
out why*:

> "My first honest evaluation showed a popularity baseline beating my hybrid on
> NDCG. That's a known artefact of full-catalogue leave-one-out — the held-out
> item comes from a long-tailed distribution, so guessing popular items captures
> real probability mass. I added popularity-matched negative sampling, which
> removes the prior, and the hybrid came out 3.7× ahead. I report both, plus
> coverage and novelty, because the baseline hits its score while recommending
> from under 2% of the catalogue and serving everyone the same list."

That answer demonstrates the thing they're actually screening for: that you can
tell the difference between a metric and a result.

### Likely follow-ups

| Question | Where the answer lives |
|---|---|
| Why ALS and not just cosine similarity? | No parameters, no generalisation beyond observed co-listens, power users dominate. `src/recsys/models/als.py` docstring. |
| Walk me through the ALS update. | The `ΣᵢcᵤᵢyᵢyᵢT = YᵀY + Yᵤᵀ(Cᵤ−I)Yᵤ` factorisation — that's why it's `O(nnz_u·f²)` and not `O(n_items·f²)`. Be able to derive this on a whiteboard. |
| How do you know your ALS is correct? | Loss decreases monotonically (asserted in tests), and it recovers planted cluster structure on synthetic data. |
| Why RRF over z-scoring? | Z-score was *worse* — standardising a spiky near-degenerate vector amplifies the spikes. Measured, in the README table. |
| How does it scale? | HNSW, ~O(log N), with the recall cost of approximation measured rather than assumed. |
| What are its weaknesses? | The Limitations section. Have all five ready. |

### Own the weaknesses out loud

The Limitations section in the README is deliberate. Candidates who volunteer
"offline metrics are a proxy; only an A/B test establishes that listeners prefer
these" read as more senior than candidates who claim their project works.

### If asked whether this started from a tutorial

Answer plainly and pivot to what you did. "The original scaffolding followed a
public project. I rebuilt the ML: the fusion was mathematically unsound, there
was no evaluation, no user model, and the collaborative tower didn't learn
anything. Here's what I found and changed." Every substantive change is
documented and measured — that documentation is what makes this answer work.

---

## What to demo, in order

You will get about ninety seconds. Do not start with the code.

1. **Evaluation tab first.** Lead with the baseline comparison chart. This
   inverts the usual order and signals immediately that you're evaluation-first.
2. **The Discover tab.** Search a track, show the mix ribbons — colour encodes
   which tower drove each result. Toggle fusion from RRF to min–max in the
   sidebar and let them watch the results collapse toward the collaborative
   tower. That's your original bug, live.
3. **"For a listener".** The user model. One line: "the original could only
   answer *what's similar to this song* — it had no user model at all."
4. **`make test` and the CI gate.** Ten seconds. 43 tests, and a build that fails
   if the model regresses below its baseline.

---

## Honest assessment

The rebuild moves this from roughly 5/10 to a genuinely strong portfolio
project — the ML content is now the strongest part rather than the weakest, and
the evaluation work is above what's typical at M.Tech placement level.

Two caveats worth holding onto. A "10/10" project is one where you can defend
every line under questioning, and that depends on you working through the ALS
derivation and the fusion argument until they're yours rather than mine — read
`als.py` and `fusion.py` closely, they're commented for exactly that. And no
single project decides a placement; this is one strong signal alongside your
coursework, your fundamentals, and how you handle the interview itself.
