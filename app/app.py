"""Resonance — a hybrid music recommender with its evaluation on the surface.

Design brief: the audience is technical. The product is not a music player, it is
an instrumented retrieval system, so the interface borrows the vernacular of a
studio console — graphite panels, amber VU-meter accents, monospaced equipment
labelling. Colour carries meaning rather than decoration: cyan is the content
tower, amber is the collaborative tower, and every recommendation shows the mix
between them.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from recsys.config import CONTENT, PATHS
from recsys.service import RecommenderService, load_bundle

st.set_page_config(page_title="Resonance — Hybrid Music Recommender",
                   page_icon="◈", layout="wide", initial_sidebar_state="expanded")

# ----------------------------------------------------------------- tokens
INK = "#0E1013"        # deep graphite ground
PANEL = "#171A20"      # console panel
EDGE = "#252A33"       # panel seam
AMBER = "#FFB454"      # collaborative tower — VU needle
CYAN = "#4FD1C5"       # content tower — data trace
TEXT = "#E6E8EC"
MUTED = "#8A929E"

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Archivo:wght@400;600;800&family=IBM+Plex+Mono:wght@400;500;600&display=swap');

.stApp {{ background:{INK}; color:{TEXT}; }}
html, body, [class*="css"] {{ font-family:'Archivo',system-ui,sans-serif; }}
#MainMenu, footer, header {{ visibility:hidden; }}
section[data-testid="stSidebar"] {{ background:{PANEL}; border-right:1px solid {EDGE}; }}

.rig-title {{
  font-family:'Archivo',sans-serif; font-weight:800; font-size:2.6rem;
  letter-spacing:-.035em; line-height:1; margin:0; color:{TEXT};
}}
.rig-sub {{
  font-family:'IBM Plex Mono',monospace; font-size:.72rem; letter-spacing:.18em;
  text-transform:uppercase; color:{MUTED}; margin-top:.5rem;
}}
.rule {{ height:1px; background:{EDGE}; margin:1.1rem 0 1.4rem; }}

.card {{
  background:{PANEL}; border:1px solid {EDGE}; border-radius:3px;
  padding:.85rem 1rem; margin-bottom:.55rem;
  display:flex; align-items:center; gap:1rem;
  transition:border-color .15s ease, transform .15s ease;
}}
.card:hover {{ border-color:{AMBER}; transform:translateX(2px); }}
.rank {{
  font-family:'IBM Plex Mono',monospace; font-size:1.05rem; font-weight:600;
  color:{MUTED}; min-width:2.2rem; text-align:right;
}}
.meta {{ flex:1; min-width:0; }}
.song {{ font-weight:600; font-size:1rem; letter-spacing:-.01em;
        white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
.artist {{ font-family:'IBM Plex Mono',monospace; font-size:.74rem;
          color:{MUTED}; text-transform:uppercase; letter-spacing:.08em;
          white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}

/* signature element: the mix ribbon — how much each tower drove this result */
.mix {{ width:150px; flex-shrink:0; }}
.mixbar {{ display:flex; height:5px; border-radius:2px; overflow:hidden;
          background:{EDGE}; }}
.mixlab {{ font-family:'IBM Plex Mono',monospace; font-size:.6rem;
          color:{MUTED}; display:flex; justify-content:space-between;
          margin-top:.32rem; letter-spacing:.06em; }}

.tag {{
  font-family:'IBM Plex Mono',monospace; font-size:.62rem; letter-spacing:.1em;
  text-transform:uppercase; color:{MUTED}; border:1px solid {EDGE};
  border-radius:2px; padding:.16rem .45rem; margin-right:.3rem;
}}
.stat {{ background:{PANEL}; border:1px solid {EDGE}; border-left:2px solid {AMBER};
        border-radius:2px; padding:.75rem .9rem; }}
.stat .k {{ font-family:'IBM Plex Mono',monospace; font-size:.63rem;
           letter-spacing:.14em; text-transform:uppercase; color:{MUTED}; }}
.stat .v {{ font-family:'Archivo',sans-serif; font-weight:800; font-size:1.5rem;
           letter-spacing:-.02em; margin-top:.15rem; }}
.stat .d {{ font-family:'IBM Plex Mono',monospace; font-size:.66rem;
           color:{MUTED}; margin-top:.15rem; }}

.note {{ font-size:.86rem; color:{MUTED}; line-height:1.55; }}
.stTabs [data-baseweb="tab-list"] {{ gap:.2rem; border-bottom:1px solid {EDGE}; }}
.stTabs [data-baseweb="tab"] {{
  font-family:'IBM Plex Mono',monospace; font-size:.72rem; letter-spacing:.12em;
  text-transform:uppercase; color:{MUTED}; background:transparent;
}}
.stTabs [aria-selected="true"] {{ color:{AMBER}; }}
@media (prefers-reduced-motion:reduce) {{ .card {{ transition:none; }} }}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ------------------------------------------------------------------ loading
@st.cache_resource(show_spinner="Loading model artifacts…")
def get_service():
    return RecommenderService(load_bundle())


def artifacts_missing() -> bool:
    return not (PATHS.catalog.exists() and PATHS.item_factors.exists())


if artifacts_missing():
    st.markdown('<p class="rig-title">Resonance</p>', unsafe_allow_html=True)
    st.markdown('<p class="rig-sub">Artifacts not built</p>', unsafe_allow_html=True)
    st.markdown('<div class="rule"></div>', unsafe_allow_html=True)
    st.error("No trained artifacts found. Build them first:")
    st.code("make demo      # synthetic data + full pipeline\n"
            "# or, with the real dataset in data/:\n"
            "make pipeline", language="bash")
    st.stop()

svc = get_service()
cat = svc.b.catalog


# ------------------------------------------------------------------ helpers
def mix_ribbon(content_share: float, collab_share: float) -> str:
    c, b = content_share * 100, collab_share * 100
    return (
        f'<div class="mix"><div class="mixbar">'
        f'<div style="width:{c:.1f}%;background:{CYAN}"></div>'
        f'<div style="width:{b:.1f}%;background:{AMBER}"></div></div>'
        f'<div class="mixlab"><span>CONTENT {c:.0f}%</span>'
        f'<span>COLLAB {b:.0f}%</span></div></div>'
    )


def song_card(rank: int, row: pd.Series, show_mix: bool = True) -> str:
    mix = mix_ribbon(row["content_share"], row["collab_share"]) if show_mix else ""
    genre = str(row.get("genre", "")).strip()
    tag = f'<span class="tag">{genre}</span>' if genre and genre != "unknown" else ""
    return (
        f'<div class="card"><div class="rank">{rank:02d}</div>'
        f'<div class="meta"><div class="song">{row["name"].title()}</div>'
        f'<div class="artist">{row["artist"].title()} {tag}</div></div>'
        f'{mix}</div>'
    )


def radar(seed: pd.Series, rec: pd.Series) -> go.Figure:
    feats = list(CONTENT.minmax_cols)
    labels = [f.replace("ness", "").replace("_", " ").title() for f in feats]
    fig = go.Figure()
    for name, row, colour in (("Seed", seed, MUTED), ("Recommended", rec, CYAN)):
        vals = [float(row[f]) for f in feats]
        fig.add_trace(go.Scatterpolar(
            r=vals + vals[:1], theta=labels + labels[:1], name=name,
            line=dict(color=colour, width=2),
            fill="toself", fillcolor="rgba(79,209,197,.12)" if colour == CYAN else "rgba(138,146,158,.08)"))
    fig.update_layout(
        polar=dict(bgcolor=PANEL,
                   radialaxis=dict(visible=True, range=[0, 1], gridcolor=EDGE,
                                   tickfont=dict(color=MUTED, size=8)),
                   angularaxis=dict(gridcolor=EDGE, tickfont=dict(color=MUTED, size=9))),
        paper_bgcolor="rgba(0,0,0,0)", showlegend=True,
        legend=dict(font=dict(color=MUTED, size=10), orientation="h", y=-.12),
        margin=dict(l=40, r=40, t=20, b=40), height=330,
        font=dict(family="IBM Plex Mono"))
    return fig


def stat(col, key: str, value: str, detail: str = ""):
    col.markdown(f'<div class="stat"><div class="k">{key}</div>'
                 f'<div class="v">{value}</div>'
                 f'<div class="d">{detail}</div></div>', unsafe_allow_html=True)


# ------------------------------------------------------------------ header
left, right = st.columns([3, 2])
with left:
    st.markdown('<p class="rig-title">Resonance</p>', unsafe_allow_html=True)
    st.markdown('<p class="rig-sub">Hybrid music retrieval · content ⊕ collaborative</p>',
                unsafe_allow_html=True)
with right:
    metrics_meta = svc.b.metrics.get("results", {}) if svc.b.metrics else {}
    trained_scale = ""
    if svc.b.metrics and "trained_on" in svc.b.metrics:
        t = svc.b.metrics["trained_on"]
        trained_scale = f'<br>TRAINED ON {t.get("n_users", 0):,} USERS'
    st.markdown(
        f'<div style="text-align:right;font-family:IBM Plex Mono,monospace;'
        f'font-size:.7rem;color:{MUTED};letter-spacing:.1em;line-height:1.9;'
        f'padding-top:1rem">'
        f'CATALOGUE {svc.b.n_items:,}<br>DEMO LISTENERS {svc.n_listeners:,}<br>'
        f'FACTORS {svc.b.item_factors.shape[1]}{trained_scale}</div>', unsafe_allow_html=True)
st.markdown('<div class="rule"></div>', unsafe_allow_html=True)


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown('<p class="rig-sub">Console</p>', unsafe_allow_html=True)
    k = st.slider("Results", 5, 25, 10)
    w_content = st.slider("Tower mix", 0.0, 1.0, 0.8, 0.05,
                          help="0 = collaborative only · 1 = content only. "
                               "Default is the value tuned offline.")
    st.markdown(
        f'<div class="mixbar" style="margin:-.4rem 0 .2rem">'
        f'<div style="width:{w_content*100:.0f}%;background:{CYAN}"></div>'
        f'<div style="width:{(1-w_content)*100:.0f}%;background:{AMBER}"></div></div>'
        f'<div class="mixlab"><span>CONTENT</span><span>COLLABORATIVE</span></div>',
        unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    strategy = st.selectbox("Fusion", ["rrf", "zscore", "minmax"], index=0,
                            format_func=lambda s: {
                                "rrf": "Reciprocal rank (default)",
                                "zscore": "Z-score",
                                "minmax": "Min–max (original)"}[s])
    diversify = st.checkbox("Diversify with MMR", value=False,
                            help="Re-ranks to reduce redundancy. Genuine diversity, "
                                 "unlike shifting weight between towers.")
    mmr_lambda = st.slider("Relevance vs variety", 0.1, 1.0, 0.7, 0.05,
                           disabled=not diversify) if diversify else None


tab_discover, tab_you, tab_eval, tab_method = st.tabs(
    ["Discover", "For a listener", "Evaluation", "Method"])


# ------------------------------------------------------------------ discover
with tab_discover:
    c1, c2 = st.columns([2, 1])
    with c1:
        query = st.text_input("Find a track", placeholder="type a song or artist…")
    hits = svc.search(query, limit=50)

    if hits.empty:
        st.markdown(f'<p class="note">Nothing matched “{query}”. '
                    f'Try a shorter fragment — search matches any part of the '
                    f'title or artist.</p>', unsafe_allow_html=True)
    else:
        options = hits["item_idx"].tolist()
        with c2:
            seed_idx = st.selectbox(
                "Seed track", options,
                format_func=lambda i: f"{cat.loc[i,'name'].title()} — {cat.loc[i,'artist'].title()}")
        seed = cat.loc[seed_idx]

        recs = svc.similar(int(seed_idx), k=k, w_content=w_content,
                           strategy=strategy, mmr_lambda=mmr_lambda)

        st.markdown('<div class="rule"></div>', unsafe_allow_html=True)
        a, b, c, d = st.columns(4)
        stat(a, "Seed", seed["name"].title()[:20], seed["artist"].title()[:24])
        stat(b, "Mean content share", f"{recs['content_share'].mean():.0%}",
             "of fused rank contribution")
        stat(c, "Catalogue reach",
             f"{recs['collab_rank'].median():.0f}",
             "median collab rank of results")
        stat(d, "Novelty",
             f"{np.mean(-np.log2(np.clip(recs['play_count']/svc.b.popularity.sum(),1e-12,None))):.1f}",
             "bits, higher = deeper cut")

        st.markdown('<div class="rule"></div>', unsafe_allow_html=True)
        col_list, col_detail = st.columns([3, 2])

        with col_list:
            html = "".join(song_card(i + 1, r) for i, r in recs.iterrows())
            st.markdown(html, unsafe_allow_html=True)

        with col_detail:
            st.markdown('<p class="rig-sub">Why this track</p>', unsafe_allow_html=True)
            pick = st.selectbox(
                "Inspect", list(range(len(recs))), label_visibility="collapsed",
                format_func=lambda i: f"{i+1:02d} · {recs.loc[i,'name'].title()}")
            row = recs.loc[pick]
            st.plotly_chart(radar(seed, row), use_container_width=True,
                            config={"displayModeBar": False})
            st.markdown(
                f'<p class="note">Ranked <b>#{int(row["content_rank"])}</b> by the '
                f'content tower and <b>#{int(row["collab_rank"])}</b> by the '
                f'collaborative tower out of {svc.b.n_items:,}. The fused score is '
                f'{row["content_share"]:.0%} content, {row["collab_share"]:.0%} '
                f'collaborative.</p>', unsafe_allow_html=True)
            raw_url = row.get("spotify_preview_url", "")
            url = str(raw_url) if pd.notna(raw_url) else ""
            if url.startswith("http"):
                st.audio(url)
            else:
                st.markdown(
                    '<p class="note">No 30-second preview available for this '
                    'track (Spotify does not provide one for every song).</p>',
                    unsafe_allow_html=True)


# ------------------------------------------------------- personalised
with tab_you:
    st.markdown('<p class="rig-sub">Personalised top-N from listening history</p>',
                unsafe_allow_html=True)
    st.markdown(
        '<p class="note">The original system could only answer “what is similar to '
        'this song?”. This tab ranks the whole catalogue for one listener from a '
        'sampled demo pool — the task the popularity baseline actually competes on. '
        'Each recommendation is solved on the fly from that listener’s history '
        'rather than looked up from a precomputed table, so the app never needs '
        'to hold a full per-user factor matrix in memory.</p>',
        unsafe_allow_html=True)
    st.markdown('<div class="rule"></div>', unsafe_allow_html=True)

    if svc.n_listeners == 0:
        st.markdown(
            '<p class="note">No demo listener pool found. Run '
            '<code>python scripts/make_servepack.py</code> after training to '
            'sample one from your interaction data.</p>', unsafe_allow_html=True)
    else:
        listener_ids = svc.listener_ids()
        demo_id = st.selectbox(
            "Listener", listener_ids, index=0,
            format_func=lambda i: f"Listener {i}")
        hist = svc.history_frame(demo_id)

        lcol, rcol = st.columns(2)
        with lcol:
            st.markdown('<p class="rig-sub">Listening history</p>', unsafe_allow_html=True)
            for _, r in hist.head(8).iterrows():
                st.markdown(
                    f'<div class="card"><div class="rank">{int(r["plays"])}</div>'
                    f'<div class="meta"><div class="song">{r["name"].title()}</div>'
                    f'<div class="artist">{r["artist"].title()}</div></div></div>',
                    unsafe_allow_html=True)
            if len(hist) > 8:
                st.markdown(f'<p class="note">+{len(hist)-8} more tracks</p>',
                            unsafe_allow_html=True)

        with rcol:
            st.markdown('<p class="rig-sub">Recommended next</p>', unsafe_allow_html=True)
            urecs = svc.for_user(demo_id, k=min(k, 12), w_content=w_content,
                                 strategy=strategy)
            for i, r in urecs.iterrows():
                st.markdown(
                    f'<div class="card"><div class="rank">{i+1:02d}</div>'
                    f'<div class="meta"><div class="song">{r["name"].title()}</div>'
                    f'<div class="artist">{r["artist"].title()}</div></div></div>',
                    unsafe_allow_html=True)

        if "genre" in hist.columns:
            st.markdown('<div class="rule"></div>', unsafe_allow_html=True)
            h = hist["genre"].value_counts(normalize=True)
            rgen = urecs["genre"].value_counts(normalize=True)
            genres = sorted(set(h.index) | set(rgen.index))
            fig = go.Figure()
            fig.add_bar(x=genres, y=[h.get(g, 0) for g in genres],
                        name="History", marker_color=MUTED)
            fig.add_bar(x=genres, y=[rgen.get(g, 0) for g in genres],
                        name="Recommended", marker_color=CYAN)
            fig.update_layout(
                barmode="group", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(family="IBM Plex Mono", color=MUTED, size=10),
                yaxis=dict(gridcolor=EDGE, tickformat=".0%"), xaxis=dict(gridcolor=EDGE),
                legend=dict(orientation="h", y=1.15), height=260,
                margin=dict(l=10, r=10, t=30, b=10))
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


# ------------------------------------------------------------------ eval
with tab_eval:
    metrics = svc.b.metrics
    if not metrics:
        st.markdown('<p class="note">No metrics found. Run <code>make evaluate</code>.</p>',
                    unsafe_allow_html=True)
    else:
        res = metrics.get("results", {})
        sampled = res.get("sampled_negatives", {})
        personalised = res.get("personalised", {})

        st.markdown('<p class="rig-sub">Protocol C · ranked against 100 '
                    'popularity-matched negatives</p>', unsafe_allow_html=True)
        st.markdown(
            '<p class="note">Full-catalogue leave-one-out flatters a popularity '
            'baseline, because the held-out track is drawn from a long-tailed '
            'distribution and guessing popular items captures real probability '
            'mass. Sampling negatives in proportion to popularity removes that '
            'prior, so what remains is genuine personalisation. These are the '
            'headline numbers.</p>', unsafe_allow_html=True)

        if sampled:
            df = pd.DataFrame(sampled).T.sort_values("NDCG@10")
            fig = go.Figure()
            colours = [AMBER if "Hybrid" in i else
                       (MUTED if "Popularity" in i else CYAN) for i in df.index]
            fig.add_bar(x=df["NDCG@10"], y=df.index, orientation="h",
                        marker_color=colours,
                        text=[f"{v:.3f}" for v in df["NDCG@10"]],
                        textposition="outside",
                        textfont=dict(family="IBM Plex Mono", color=TEXT, size=11))
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(family="IBM Plex Mono", color=MUTED, size=11),
                xaxis=dict(title="NDCG@10", gridcolor=EDGE),
                yaxis=dict(gridcolor=EDGE), height=300,
                margin=dict(l=10, r=60, t=10, b=40))
            st.plotly_chart(fig, use_container_width=True,
                            config={"displayModeBar": False})

            best = df["NDCG@10"].idxmax()
            pop = df.loc[[i for i in df.index if "Popularity" in i][0], "NDCG@10"]
            a, b, c = st.columns(3)
            stat(a, "Best model", f"{df['NDCG@10'].max():.3f}", str(best)[:34])
            stat(b, "Popularity baseline", f"{pop:.3f}", "non-personalised control")
            stat(c, "Lift", f"{df['NDCG@10'].max()/pop:.1f}×", "over the baseline")

        st.markdown('<div class="rule"></div>', unsafe_allow_html=True)
        st.markdown('<p class="rig-sub">Accuracy is not the whole story</p>',
                    unsafe_allow_html=True)
        st.markdown(
            '<p class="note">On full-catalogue ranking the popularity baseline '
            'scores higher — while recommending from under 2% of the catalogue '
            'and serving nearly every listener the same list. Coverage, novelty '
            'and personalisation are what separate a usable system from a '
            'leaderboard artefact.</p>', unsafe_allow_html=True)
        if personalised:
            pdf = pd.DataFrame(personalised).T
            show = ["NDCG@10", "Recall@10", "CatalogCoverage",
                    "Novelty", "Personalisation"]
            show = [c for c in show if c in pdf.columns]
            st.dataframe(pdf[show].round(4), use_container_width=True)

        if svc.b.sweep:
            st.markdown('<div class="rule"></div>', unsafe_allow_html=True)
            st.markdown('<p class="rig-sub">Fusion weight sweep</p>',
                        unsafe_allow_html=True)
            sw = pd.DataFrame(svc.b.sweep)
            fig = go.Figure()
            fig.add_scatter(x=sw["w_content"], y=sw["NDCG@10"], mode="lines+markers",
                            line=dict(color=AMBER, width=2),
                            marker=dict(size=6, color=AMBER), name="NDCG@10")
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(family="IBM Plex Mono", color=MUTED, size=11),
                xaxis=dict(title="content weight", gridcolor=EDGE),
                yaxis=dict(title="NDCG@10", gridcolor=EDGE),
                height=260, margin=dict(l=10, r=10, t=10, b=40))
            st.plotly_chart(fig, use_container_width=True,
                            config={"displayModeBar": False})

        if svc.b.ann_bench:
            st.markdown('<div class="rule"></div>', unsafe_allow_html=True)
            st.markdown('<p class="rig-sub">Retrieval benchmark</p>',
                        unsafe_allow_html=True)
            st.dataframe(pd.DataFrame(svc.b.ann_bench).T, use_container_width=True)


# ------------------------------------------------------------------ method
with tab_method:
    st.markdown('<p class="rig-sub">How it works</p>', unsafe_allow_html=True)
    st.markdown(f"""
<div class="note">

**Two towers.** The content tower encodes tags, audio features and metadata,
weights each feature group so ten audio dimensions are not drowned out by five
thousand sparse text dimensions, and projects to {svc.b.content_emb.shape[1]}
dimensions with truncated SVD. The collaborative tower is implicit-feedback ALS
on BM25-weighted playcounts, giving {svc.b.item_factors.shape[1]} learned
factors per track — trained with a from-scratch NumPy implementation at small
scale, and with the `implicit` library (same algorithm, C++/Cython backend) for
the real 962K-user run this app is served from.

**Fusion.** Scores from the two towers live on incompatible distributions —
content cosine is dense and bell-shaped, collaborative cosine is near-zero almost
everywhere with a thin spike. Rescaling them onto a common interval does not make
them comparable, so a nominal 50/50 weight is not a 50/50 blend. Reciprocal rank
fusion consumes ranks rather than raw scores and is immune to the mismatch; the
weight is tuned offline on a validation split, separate from the test split
these evaluation numbers are reported on.

**Diversity.** Shifting weight toward the collaborative tower increases
popularity bias, which tends to make results *less* varied. Maximal marginal
relevance re-ranking is the mechanism that actually trades relevance for variety,
and it is exposed as its own control.

**Retrieval.** Recommendations are served with an exact cosine scan against the
catalogue — at this catalogue size (30K items) that's sub-millisecond and
measurably faster than an approximate index. An HNSW graph index is built and
benchmarked alongside it (`reports/ann_benchmark.json`) to quantify the
recall/latency trade-off an approximate index would introduce at larger scale,
rather than assuming ANN retrieval is needed.

</div>
""", unsafe_allow_html=True)

st.markdown('<div class="rule"></div>', unsafe_allow_html=True)
st.markdown(
    f'<p style="font-family:IBM Plex Mono,monospace;font-size:.63rem;'
    f'color:{MUTED};letter-spacing:.12em">RESONANCE · HYBRID RECOMMENDER</p>',
    unsafe_allow_html=True)