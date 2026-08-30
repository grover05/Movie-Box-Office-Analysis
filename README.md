# 🎬 Movie Box Office Performance Analysis System

A data-driven framework for unveiling cinematic commercial potential — built
in Python with Pandas, Seaborn/Matplotlib, scikit-learn and an interactive
Streamlit dashboard. Mirrors the workflow from the project deck:

```
01. Collection   ->  scrape/gather movie datasets
02. Preprocess   ->  clean duplicates, nulls, normalize scales (Pandas)
03. EDA & Visuals -> correlations, outliers, variance (Seaborn/Matplotlib)
04. Dashboard    ->  interactive Streamlit report with filters & trends
```

## What it answers

- **Financial Scale** — where does production budget stop efficiently
  driving revenue (diminishing returns)?
- **Creative Power** — what's the measurable premium of specific
  directors / lead actors / studios?
- **Seasonal Patterns** — which release months/windows maximize revenue?
- **Budget-to-Revenue Mapping** — a trained ML model predicts expected
  revenue/ROI for a new movie concept before it's greenlit.

## Project structure

```
movie-box-office-analysis/
├── app.py                  # Streamlit dashboard (main entry point)
├── run_pipeline.py         # Runs steps 01-03 + model training in one go
├── requirements.txt
├── src/
│   ├── generate_data.py    # 01. Collection (synthetic-but-realistic sample data)
│   ├── preprocess.py       # 02. Preprocess
│   ├── eda.py               # 03. EDA & Visuals -> saves PNGs to /figures
│   └── train_model.py       # Budget-to-Revenue prediction model
├── data/                    # CSVs + trained model land here (gitignored)
├── figures/                 # Generated charts land here (gitignored)
└── .streamlit/config.toml   # Dashboard theme
```

### About the sample data
This project ships with **no external data dependency** so it runs
anywhere immediately: `src/generate_data.py` creates a realistic
synthetic dataset (budget/genre/director/season effects on revenue are
encoded on purpose so every chart and model behaves like it would on a
real dataset). To use **real data** instead, download a dataset such as
[TMDB 5000 Movies](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata)
or [The Movies Dataset](https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset)
from Kaggle, save it as `data/movies_raw.csv` with matching column names
(or adjust `src/preprocess.py`), and re-run the pipeline.

## Quick start (local / VS Code)

1. **Open the folder in VS Code** (`File → Open Folder…`), then open a
   terminal (`` Ctrl+` ``).

2. **Create a virtual environment & install dependencies:**
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # macOS/Linux:
   source .venv/bin/activate

   pip install -r requirements.txt
   ```

3. **Run the full pipeline** (generates data → cleans it → makes charts
   → trains the prediction model):
   ```bash
   python run_pipeline.py
   ```
   Or run each stage individually:
   ```bash
   python src/generate_data.py
   python src/preprocess.py
   python src/eda.py
   python src/train_model.py
   ```

4. **Launch the dashboard:**
   ```bash
   streamlit run app.py
   ```
   It opens automatically at `http://localhost:8501`.

   > Tip: in VS Code you can also just press **F5** and pick
   > "Launch Streamlit Dashboard" (configured in `.vscode/launch.json`).

The dashboard is also self-healing — if you skip straight to
`streamlit run app.py` without running the pipeline first, it will
auto-generate and clean the sample data on first load. The **Predict
Revenue** tab only activates once you've run `src/train_model.py` (or
the full pipeline).

## Deploying it

### Option A — Streamlit Community Cloud (free, easiest)
1. Push this folder to a new GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app**.
3. Select your repo/branch, set **Main file path** to `app.py`.
4. Click **Deploy**. Streamlit installs `requirements.txt` automatically
   and gives you a public `*.streamlit.app` URL.
5. (Optional) In the app's "Advanced settings," add a startup command or
   simply run `python run_pipeline.py` once locally and commit the
   generated `data/*.csv` + `data/model.pkl` if you'd rather ship
   pre-built artifacts instead of regenerating them on first load.

### Option B — Render / Railway / any Docker host
Add this `Dockerfile` (not included by default, to keep the repo
minimal) at the project root:
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY . .
RUN pip install --no-cache-dir -r requirements.txt
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```
Then point your host (Render/Railway/Fly.io) at the repo — it will
build the image and expose port 8501.

### Option C — Hugging Face Spaces
Create a new Space → SDK: **Streamlit** → push this repo's contents.
Spaces reads `requirements.txt` and `app.py` automatically.

## Tech stack

| Layer            | Tool                                   |
|-------------------|-----------------------------------------|
| Data wrangling    | pandas, numpy                          |
| Static EDA charts | seaborn, matplotlib                    |
| Interactive charts| plotly                                 |
| Modeling          | scikit-learn (RandomForestRegressor)   |
| Dashboard         | streamlit                              |

## Extending this project
- Swap `src/generate_data.py` for a real scraper hitting Kaggle/IMDb/Box
  Office Mojo exports, or point `src/preprocess.py` at your own CSV.
- Add a `.dotenv`-driven config for API keys if you plug in a live
  data source (e.g. TMDB API).
- Add authentication in front of the Streamlit app via
  `streamlit-authenticator` if deploying for a studio's internal use.

---
Built to accompany the *Movie Box Office Performance Analysis System*
project deck. Data analytics doesn't replace the artistic vision of
storytelling — it empowers creators to navigate financial realities and
reduce upfront investment risk.
