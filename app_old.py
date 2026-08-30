"""
app.py
------
Movie Box Office Performance Analysis System - Unified Decision Dashboard.

This is the Streamlit entry point (step 04 of the project workflow:
"Compiling insights into active filters and trend charts inside
interactive... Streamlit reports"). It ties together the cleaned
dataset, the EDA charts, and the trained prediction model into one
interactive, filterable report.

Run locally:
    streamlit run app.py

Deploy free on Streamlit Community Cloud:
    1. Push this repo to GitHub
    2. Go to https://share.streamlit.io -> New app
    3. Point it at this repo, branch, and app.py
    (see README.md for full deploy instructions)
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_PATH = DATA_DIR / "movies_raw.csv"
CLEAN_PATH = DATA_DIR / "movies_clean.csv"
MODEL_PATH = DATA_DIR / "model.pkl"

st.set_page_config(
    page_title="Movie Box Office Performance Analysis System",
    page_icon="🎬",
    layout="wide",
)


# ----------------------------------------------------------------------
# Data loading / self-healing bootstrap
# ----------------------------------------------------------------------
@st.cache_data
def get_data():
    """Load cleaned data, generating + cleaning it on first run if needed."""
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
budget_min, budget_max = float(df["budget_usd"].min()), float(df["budget_usd"].max())
budget_range = st.sidebar.slider(
    "Budget (USD)", 0.0, float(budget_max),
    (0.0, float(budget_max)), format="$%.0f"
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
            filtered, x="budget_tier", y="roi_pct",
            category_orders={"budget_tier": tier_order},
            title="ROI % by Budget Tier (diminishing-returns threshold)",
            points=False,
        )
        st.plotly_chart(fig3, use_container_width=True)
    with c4:
        top_movies = filtered.nlargest(10, "revenue_usd")[["title", "revenue_usd", "genre"]]
        fig4 = px.bar(
            top_movies.sort_values("revenue_usd"), x="revenue_usd", y="title",
            color="genre", orientation="h", title="Top 10 Highest-Grossing Movies (in view)"
        )
        st.plotly_chart(fig4, use_container_width=True)

# ----------------------------------------------------------------------
# Tab 2 - Genre & Seasonal
# ----------------------------------------------------------------------
with tab2:
    c1, c2 = st.columns(2)
    with c1:
        fig = px.box(
            filtered, x="genre", y="revenue_usd",
            title="Revenue Potential by Genre",
            category_orders={"genre": filtered.groupby("genre")["revenue_usd"]
                              .median().sort_values(ascending=False).index.tolist()},
        )
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        month_order = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                       "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        monthly = (filtered.groupby("release_month_name")["revenue_usd"]
                   .mean().reindex(month_order).reset_index())
        fig2 = px.bar(
            monthly, x="release_month_name", y="revenue_usd",
            title="Average Revenue by Release Month",
            labels={"release_month_name": "Month", "revenue_usd": "Avg Revenue (USD)"},
        )
        st.plotly_chart(fig2, use_container_width=True)

    fig3 = px.sunburst(
        filtered, path=["release_season", "genre"], values="revenue_usd",
        title="Revenue Share: Season -> Genre"
    )
    st.plotly_chart(fig3, use_container_width=True)

# ----------------------------------------------------------------------
# Tab 3 - Directors & Studios
# ----------------------------------------------------------------------
with tab3:
    c1, c2 = st.columns(2)
    with c1:
        top_dirs = (filtered.groupby("director")["roi_pct"].mean()
                    .sort_values(ascending=False).head(10).reset_index())
        fig = px.bar(
            top_dirs.sort_values("roi_pct"), x="roi_pct", y="director",
            orientation="h", title="Top 10 Directors by Avg ROI % (Creative Premium)"
        )
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        studio_rev = (filtered.groupby("studio")["revenue_usd"].sum()
                      .sort_values(ascending=False).head(10).reset_index())
        fig2 = px.bar(
            studio_rev.sort_values("revenue_usd"), x="revenue_usd", y="studio",
            orientation="h", title="Total Revenue by Studio (Top 10)"
        )
        st.plotly_chart(fig2, use_container_width=True)

# ----------------------------------------------------------------------
# Tab 4 - Explore raw filtered data
# ----------------------------------------------------------------------
with tab4:
    st.subheader("Filtered Dataset")
    show_cols = ["title", "genre", "director", "lead_actor", "studio",
                 "release_year", "release_month_name", "budget_usd",
                 "revenue_usd", "roi_pct", "imdb_rating"]
    st.dataframe(filtered[show_cols].sort_values("revenue_usd", ascending=False),
                 use_container_width=True, height=500)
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
