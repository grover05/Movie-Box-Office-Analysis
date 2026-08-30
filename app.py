"""
app.py
------
Movie Box Office Performance Analysis System - Unified Decision Dashboard.

Visual refresh:
  - White background with a subtle, opaque movie-poster collage behind it
    (posters are dimmed under a white overlay so text stays readable).
  - Revenue-share chart is now a doughnut that "pops" a slice out in 3D
    when you hover over it (built with Chart.js, embedded via components.html).
  - Every chart uses one consistent color scheme across the whole app:
        budget / revenue  -> continuous color scales
        genre / director / actor / studio / release_month -> fixed,
        deterministic categorical palettes (same category = same color
        everywhere, even across different tabs/filters).

Run locally:
    streamlit run app.py
"""

import base64
import hashlib
import json
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
POSTER_DIR = BASE_DIR / "assets" / "posters"
RAW_PATH = DATA_DIR / "movies_raw.csv"
CLEAN_PATH = DATA_DIR / "movies_clean.csv"
MODEL_PATH = DATA_DIR / "model.pkl"

st.set_page_config(
    page_title="Movie Box Office Performance Analysis System",
    page_icon="🎬",
    layout="wide",
)

# =====================================================================
# COLOR SYSTEM — one consistent palette used everywhere in the app
# =====================================================================

# Continuous fields (numbers) -> plotly continuous colorscales
BUDGET_SCALE = "Blues"
REVENUE_SCALE = "Greens"

# Fixed hand-picked colors for genre (curated, since there are few of them)
GENRE_COLORS = {
    "Action": "#E63946", "Comedy": "#F4A261", "Drama": "#2A9D8F",
    "Horror": "#5C3D99", "Adventure": "#264653", "Sci-Fi": "#457B9D",
    "Romance": "#E76F51", "Thriller": "#1D3557", "Animation": "#FFB703",
    "Fantasy": "#8338EC", "Family": "#06D6A0", "Crime": "#3A0CA3",
}

# Fixed cyclic palette for release month (Jan -> Dec)
MONTH_ORDER = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
MONTH_PALETTE = [
    "#264653", "#2A9D8F", "#8AB17D", "#E9C46A", "#F4A261", "#E76F51",
    "#E63946", "#B5179E", "#7209B7", "#3A0CA3", "#4361EE", "#4CC9F0",
]
MONTH_COLORS = dict(zip(MONTH_ORDER, MONTH_PALETTE))

# Large qualitative pool for high-cardinality fields (director / actor / studio)
_QUALITATIVE_POOL = (
    px.colors.qualitative.Set3
    + px.colors.qualitative.Bold
    + px.colors.qualitative.Pastel
    + px.colors.qualitative.Safe
)


def stable_color(value: str, pool=_QUALITATIVE_POOL) -> str:
    """Deterministic color for a value: same director/actor/studio always
    gets the same color, everywhere in the app, regardless of filtering."""
    idx = int(hashlib.md5(str(value).encode()).hexdigest(), 16) % len(pool)
    return pool[idx]


def build_color_map(values) -> dict:
    """Build a {category: color} map using stable_color for arbitrary,
    unbounded categorical columns (director, lead_actor, studio, ...)."""
    return {v: stable_color(v) for v in sorted(set(values))}


def genre_color_map(values) -> dict:
    """Genre map: use the curated palette when we know the genre, else
    fall back to a deterministic color so nothing is ever un-colored."""
    return {g: GENRE_COLORS.get(g, stable_color(g)) for g in sorted(set(values))}


def month_color_map(values) -> dict:
    return {m: MONTH_COLORS.get(m, stable_color(m)) for m in sorted(set(values))}


# =====================================================================
# BACKGROUND — white app background with a dimmed movie-poster collage
# =====================================================================

@st.cache_data(show_spinner=False)
def get_poster_background():
    """Tile whatever posters are found in assets/posters/ into one image,
    base64-encode it, and return a CSS background layer that sits a
    semi-transparent WHITE overlay on top so all foreground text/charts
    stay fully readable. Falls back to plain white if no posters exist."""
    if not POSTER_DIR.exists():
        return None
    files = sorted(POSTER_DIR.glob("*.jpg")) + sorted(POSTER_DIR.glob("*.jpeg")) + sorted(POSTER_DIR.glob("*.png"))
    if not files:
        return None

    from PIL import Image

    tile_w, tile_h, cols = 160, 240, 6
    files = files[: cols * 3]  # cap collage size
    rows = max(1, -(-len(files) // cols))
    collage = Image.new("RGB", (cols * tile_w, rows * tile_h), "white")
    for i, f in enumerate(files):
        try:
            im = Image.open(f).convert("RGB").resize((tile_w, tile_h))
        except Exception:
            continue
        x, y = (i % cols) * tile_w, (i // cols) * tile_h
        collage.paste(im, (x, y))

    buf = BytesIO()
    collage.save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode()
    return b64, cols * tile_w, rows * tile_h


_poster = get_poster_background()

if _poster:
    _b64, _w, _h = _poster
    _bg_image = (
        f'linear-gradient(rgba(255,255,255,0.87), rgba(255,255,255,0.87)), '
        f'url("data:image/png;base64,{_b64}")'
    )
    _bg_size = f"background-size: {_w}px {_h}px;"
else:
    # No posters supplied yet -> plain white. Drop .jpg/.png poster files
    # into ./assets/posters/ and rerun to get the opaque poster backdrop.
    _bg_image = "#ffffff"
    _bg_size = ""

st.markdown(
    f"""
    <style>
        .stApp {{
            background-image: {_bg_image};
            {_bg_size}
            background-repeat: repeat;
            background-attachment: fixed;
            color: #1a1a1a;
        }}
        /* keep sidebar solid so filters stay easy to read */
        section[data-testid="stSidebar"] {{
            background-color: rgba(255, 255, 255, 0.97);
            border-right: 1px solid #e6e6e6;
        }}
        h1, h2, h3, h4, h5, h6, p, label, span, div {{
            color: #1a1a1a;
        }}
        /* translucent white cards behind charts/metrics so posters never
           fight with the data underneath them */
        div[data-testid="stMetric"], div[data-testid="stVerticalBlockBorderWrapper"] {{
            background: rgba(255, 255, 255, 0.75);
            border-radius: 12px;
            padding: 6px;
        }}
        .stTabs [data-baseweb="tab-list"] {{
            background: rgba(255, 255, 255, 0.85);
            border-radius: 10px;
            padding: 4px;
        }}
    </style>
    """,
    unsafe_allow_html=True,
)

if not _poster:
    st.sidebar.caption(
        "🖼️ Tip: add poster images to `assets/posters/` to enable the "
        "opaque poster backdrop."
    )


# =====================================================================
# 3D HOVER-POP DOUGHNUT (Chart.js) — used for revenue-share breakdowns
# =====================================================================

def render_3d_donut(labels, values, colors, title="", height=420, key=""):
    """Interactive doughnut chart where the slice under the cursor pops
    outward with a drop shadow for a 3D feel (Chart.js hoverOffset)."""
    data = {
        "labels": [str(l) for l in labels],
        "datasets": [{
            "data": [float(v) for v in values],
            "backgroundColor": colors,
            "borderColor": "#ffffff",
            "borderWidth": 3,
            "hoverOffset": 28,
            "hoverBorderWidth": 4,
        }],
    }
    title_json = json.dumps(title)
    html = f"""
    <div style="background:transparent;">
      <canvas id="donut_{key}" height="{height}"></canvas>
    </div>
    <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.4/dist/chart.umd.min.js"></script>
    <script>
      const ctx_{key} = document.getElementById('donut_{key}').getContext('2d');
      const shadowPlugin_{key} = {{
        id: 'shadowPlugin_{key}',
        beforeDraw: (chart) => {{
          const c = chart.ctx;
          c.save();
          c.shadowColor = 'rgba(0,0,0,0.35)';
          c.shadowBlur = 18;
          c.shadowOffsetX = 0;
          c.shadowOffsetY = 10;
        }},
        afterDraw: (chart) => {{ chart.ctx.restore(); }}
      }};
      new Chart(ctx_{key}, {{
        type: 'doughnut',
        data: {json.dumps(data)},
        options: {{
          responsive: true,
          maintainAspectRatio: false,
          cutout: '52%',
          animation: {{ animateRotate: true, animateScale: true, duration: 700 }},
          plugins: {{
            title: {{ display: true, text: {title_json}, font: {{ size: 18 }}, color: '#1a1a1a' }},
            legend: {{ position: 'right', labels: {{ color: '#1a1a1a', font: {{ size: 13 }} }} }},
            tooltip: {{
              callbacks: {{
                label: function(ctx) {{
                  const total = ctx.dataset.data.reduce((a,b) => a+b, 0);
                  const pct = (ctx.parsed / total * 100).toFixed(1);
                  return ctx.label + ': $' + Number(ctx.parsed).toLocaleString() + ' (' + pct + '%)';
                }}
              }}
            }}
          }}
        }},
        plugins: [shadowPlugin_{key}]
      }});
    </script>
    """
    components.html(html, height=height + 40)


# ----------------------------------------------------------------------
# Data loading / self-healing bootstrap
# ----------------------------------------------------------------------
@st.cache_data
def get_data():
    if not CLEAN_PATH.exists():
        import sys
        sys.path.insert(0, str(BASE_DIR / "src"))
        from generate_data import generate
        from preprocess import clean

        if not RAW_PATH.exists():
            DATA_DIR.mkdir(exist_ok=True)
            generate().to_csv(RAW_PATH, index=False)
        raw = pd.read_csv(RAW_PATH)
        cleaned = clean(raw)
        cleaned.to_csv(CLEAN_PATH, index=False)

    return pd.read_csv(CLEAN_PATH)


@st.cache_resource
def get_model():
    if MODEL_PATH.exists():
        import joblib
        return joblib.load(MODEL_PATH)
    return None


df = get_data()
model_bundle = get_model()

# ----------------------------------------------------------------------
# Sidebar filters
# ----------------------------------------------------------------------
st.sidebar.title("🎬 Filters")
st.sidebar.caption("Movie Box Office Performance Analysis System")

genres = st.sidebar.multiselect("Genre", sorted(df["genre"].unique()), default=[])
studios = st.sidebar.multiselect("Studio", sorted(df["studio"].unique()), default=[])
year_min, year_max = int(df["release_year"].min()), int(df["release_year"].max())
year_range = st.sidebar.slider("Release Year", year_min, year_max, (year_min, year_max))
budget_max = float(df["budget_usd"].max())
budget_range = st.sidebar.slider(
    "Budget (USD)", 0.0, budget_max, (0.0, budget_max), format="$%.0f"
)

filtered = df[
    (df["release_year"].between(*year_range)) &
    (df["budget_usd"].between(*budget_range))
]
if genres:
    filtered = filtered[filtered["genre"].isin(genres)]
if studios:
    filtered = filtered[filtered["studio"].isin(studios)]

st.sidebar.markdown("---")
st.sidebar.metric("Movies in view", f"{len(filtered):,}")

# ----------------------------------------------------------------------
# Header + KPIs
# ----------------------------------------------------------------------
st.title("🎬 Movie Box Office Performance Analysis System")
st.caption("A data-driven framework for unveiling cinematic commercial potential")

k1, k2, k3, k4 = st.columns(4)
k1.metric("Total Movies", f"{len(filtered):,}")
k2.metric("Avg Budget", f"${filtered['budget_usd'].mean():,.0f}" if len(filtered) else "—")
k3.metric("Avg Revenue", f"${filtered['revenue_usd'].mean():,.0f}" if len(filtered) else "—")
k4.metric("Avg ROI", f"{filtered['roi_pct'].mean():,.1f}%" if len(filtered) else "—")

st.markdown("---")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Overview", "🎭 Genre & Seasonal", "🎬 Directors & Studios",
    "🔍 Explore Data", "🔮 Predict Revenue"
])

# ----------------------------------------------------------------------
# Tab 1 - Overview
# ----------------------------------------------------------------------
with tab1:
    c1, c2 = st.columns(2)
    with c1:
        fig = px.scatter(
            filtered, x="budget_usd", y="revenue_usd", color="genre",
            color_discrete_map=genre_color_map(filtered["genre"]),
            hover_data=["title", "director", "release_year"],
            title="Budget-to-Revenue Mapping",
            labels={"budget_usd": "Budget (USD)", "revenue_usd": "Revenue (USD)"},
        )
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        corr_cols = ["budget_usd", "revenue_usd", "profit_usd", "roi_pct",
                     "imdb_rating", "runtime_min", "vote_count"]
        corr = filtered[corr_cols].corr()
        fig2 = px.imshow(
            corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
            title="Correlation Matrix of Key Metrics"
        )
        st.plotly_chart(fig2, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        tier_order = ["Micro-Budget (<$5M)", "Indie ($5-30M)",
                      "Mid-Budget ($30-100M)", "Blockbuster (>$100M)"]
        fig3 = px.box(
            filtered, x="budget_tier", y="roi_pct", color="budget_tier",
            category_orders={"budget_tier": tier_order},
            color_discrete_sequence=px.colors.sequential.Blues_r,
            title="ROI % by Budget Tier (diminishing-returns threshold)",
            points=False,
        )
        fig3.update_layout(showlegend=False)
        st.plotly_chart(fig3, use_container_width=True)
    with c4:
        top_movies = filtered.nlargest(10, "revenue_usd")[["title", "revenue_usd", "genre"]]
        fig4 = px.bar(
            top_movies.sort_values("revenue_usd"), x="revenue_usd", y="title",
            color="genre", color_discrete_map=genre_color_map(top_movies["genre"]),
            orientation="h", title="Top 10 Highest-Grossing Movies (in view)"
        )
        st.plotly_chart(fig4, use_container_width=True)

# ----------------------------------------------------------------------
# Tab 2 - Genre & Seasonal
# ----------------------------------------------------------------------
with tab2:
    c1, c2 = st.columns(2)
    with c1:
        fig = px.box(
            filtered, x="genre", y="revenue_usd", color="genre",
            color_discrete_map=genre_color_map(filtered["genre"]),
            title="Revenue Potential by Genre",
            category_orders={"genre": filtered.groupby("genre")["revenue_usd"]
                              .median().sort_values(ascending=False).index.tolist()},
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        monthly = (filtered.groupby("release_month_name")["revenue_usd"]
                   .mean().reindex(MONTH_ORDER).reset_index())
        fig2 = px.bar(
            monthly, x="release_month_name", y="revenue_usd",
            color="release_month_name", color_discrete_map=month_color_map(MONTH_ORDER),
            title="Average Revenue by Release Month",
            labels={"release_month_name": "Month", "revenue_usd": "Avg Revenue (USD)"},
        )
        fig2.update_layout(showlegend=False)
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("#### 🍩 Revenue Share by Genre — hover a slice to pop it out")
    genre_share = (
        filtered.groupby("genre")["revenue_usd"].sum().sort_values(ascending=False).reset_index()
    )
    gmap = genre_color_map(genre_share["genre"])
    render_3d_donut(
        labels=genre_share["genre"].tolist(),
        values=genre_share["revenue_usd"].tolist(),
        colors=[gmap[g] for g in genre_share["genre"]],
        title="Revenue Share by Genre",
        key="genre_revenue",
    )

    st.markdown("#### 🍩 Revenue Share by Season")
    season_share = (
        filtered.groupby("release_season")["revenue_usd"].sum().sort_values(ascending=False).reset_index()
    )
    smap = build_color_map(season_share["release_season"])
    render_3d_donut(
        labels=season_share["release_season"].tolist(),
        values=season_share["revenue_usd"].tolist(),
        colors=[smap[s] for s in season_share["release_season"]],
        title="Revenue Share by Season",
        key="season_revenue",
    )

# ----------------------------------------------------------------------
# Tab 3 - Directors & Studios
# ----------------------------------------------------------------------
with tab3:
    c1, c2 = st.columns(2)
    with c1:
        top_dirs = (filtered.groupby("director")["roi_pct"].mean()
                    .sort_values(ascending=False).head(10).reset_index())
        dmap = build_color_map(top_dirs["director"])
        fig = px.bar(
            top_dirs.sort_values("roi_pct"), x="roi_pct", y="director",
            color="director", color_discrete_map=dmap,
            orientation="h", title="Top 10 Directors by Avg ROI % (Creative Premium)"
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        studio_rev = (filtered.groupby("studio")["revenue_usd"].sum()
                      .sort_values(ascending=False).head(10).reset_index())
        stmap = build_color_map(studio_rev["studio"])
        fig2 = px.bar(
            studio_rev.sort_values("revenue_usd"), x="revenue_usd", y="studio",
            color="studio", color_discrete_map=stmap,
            orientation="h", title="Total Revenue by Studio (Top 10)"
        )
        fig2.update_layout(showlegend=False)
        st.plotly_chart(fig2, use_container_width=True)

    if "lead_actor" in filtered.columns:
        top_actors = (filtered.groupby("lead_actor")["revenue_usd"].mean()
                      .sort_values(ascending=False).head(10).reset_index())
        amap = build_color_map(top_actors["lead_actor"])
        fig3 = px.bar(
            top_actors.sort_values("revenue_usd"), x="revenue_usd", y="lead_actor",
            color="lead_actor", color_discrete_map=amap,
            orientation="h", title="Top 10 Lead Actors by Avg Revenue"
        )
        fig3.update_layout(showlegend=False)
        st.plotly_chart(fig3, use_container_width=True)

# ----------------------------------------------------------------------
# Tab 4 - Explore raw filtered data
# ----------------------------------------------------------------------
with tab4:
    st.subheader("Filtered Dataset")
    show_cols = ["title", "genre", "director", "lead_actor", "studio",
                 "release_year", "release_month_name", "budget_usd",
                 "revenue_usd", "roi_pct", "imdb_rating"]
    styled = filtered[show_cols].sort_values("revenue_usd", ascending=False)
    st.dataframe(
        styled.style.background_gradient(subset=["budget_usd"], cmap=BUDGET_SCALE)
                    .background_gradient(subset=["revenue_usd"], cmap=REVENUE_SCALE),
        use_container_width=True, height=500,
    )
    st.download_button(
        "⬇️ Download filtered data as CSV",
        filtered[show_cols].to_csv(index=False).encode("utf-8"),
        "filtered_movies.csv", "text/csv"
    )

# ----------------------------------------------------------------------
# Tab 5 - Predict Revenue (uses trained model if available)
# ----------------------------------------------------------------------
with tab5:
    st.subheader("🔮 Predict Revenue for a New Movie Concept")
    st.caption(
        "Validate a film choice before script finalization - enter the "
        "concept's parameters and get an estimated revenue range."
    )

    if model_bundle is None:
        st.warning(
            "No trained model found yet. Run `python src/train_model.py` "
            "once (locally, or in a startup script) to enable predictions."
        )
    else:
        pipe = model_bundle["pipeline"]
        r2, mae = model_bundle["r2"], model_bundle["mae"]
        st.info(f"Model quality on held-out test data: R² = {r2:.2f}, "
                f"average error ≈ ${mae:,.0f}")

        c1, c2, c3 = st.columns(3)
        with c1:
            in_genre = st.selectbox("Genre", sorted(df["genre"].unique()))
            in_budget = st.number_input("Budget (USD)", min_value=100_000,
                                         max_value=400_000_000, value=50_000_000, step=1_000_000)
        with c2:
            in_director = st.selectbox("Director", sorted(df["director"].unique()))
            in_studio = st.selectbox("Studio", sorted(df["studio"].unique()))
        with c3:
            in_month = st.selectbox("Release Month", list(range(1, 13)),
                                     format_func=lambda m: pd.Timestamp(2024, m, 1).strftime("%B"))
            in_rating = st.slider("Expected IMDb Rating", 1.0, 9.5, 6.8, 0.1)
            in_runtime = st.slider("Runtime (min)", 75, 195, 115)

        season_map = {1: "Off-Peak", 2: "Off-Peak", 3: "Spring", 4: "Spring",
                      5: "Summer", 6: "Summer", 7: "Summer", 8: "Spring",
                      9: "Off-Peak", 10: "Off-Peak", 11: "Holiday", 12: "Holiday"}

        if st.button("Predict Revenue", type="primary"):
            input_row = pd.DataFrame([{
                "budget_usd": in_budget, "release_month": in_month,
                "runtime_min": in_runtime, "imdb_rating": in_rating,
                "genre": in_genre, "director": in_director,
                "studio": in_studio, "release_season": season_map[in_month],
            }])
            pred = pipe.predict(input_row)[0]
            roi = (pred - in_budget) / in_budget * 100

            r1, r2_, r3 = st.columns(3)
            r1.metric("Predicted Revenue", f"${pred:,.0f}")
            r2_.metric("Predicted Profit", f"${pred - in_budget:,.0f}")
            r3.metric("Predicted ROI", f"{roi:,.1f}%")

st.markdown("---")
st.caption(
    "Movie Box Office Performance Analysis System · Built with Python, "
    "Pandas, scikit-learn & Streamlit · Data analytics doesn't replace "
    "creative vision - it reduces upfront investment risk."
)