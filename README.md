# Check Dam Site Selection — Karnataka Sub-Watershed
### ML-Based Geospatial Suitability & Multi-Objective Optimization

[![Stage](https://img.shields.io/badge/Stage-0%20Setup-blue)]()
[![Python](https://img.shields.io/badge/Python-3.11%2B-green)]()
[![License](https://img.shields.io/badge/License-MIT-yellow)]()

---

## What This Project Does

This system identifies **optimal locations for check dams** in a small sub-watershed in Karnataka using:

1. **Machine Learning (Random Forest / XGBoost)** — scores every candidate stream location for suitability based on terrain, soil, rainfall, and land use features.
2. **Multi-Objective Optimization (NSGA-II)** — among high-scoring candidates, finds Pareto-optimal sites that maximize water storage while minimizing construction cost proxy and farmland submergence.
3. **Interactive Web Dashboard (Leaflet)** — displays recommended sites with explanations, hosted on GitHub Pages.

> **Scope:** This project focuses on **check dams only**. Farm ponds and percolation tanks are designated future work — the code is structured so they can be added later with minimal refactoring.

---

## Key Results

> *Will be filled in after Stage 6 (Real Modelling) and Stage 7 (Optimization).*

- Study area: TBD (sub-watershed, Karnataka)
- Number of candidate sites evaluated: TBD
- Best model AUC-ROC: TBD
- Pareto-optimal sites recommended: TBD

---

## Repository Structure

```
checkdam-siting/
├── README.md              ← You are here
├── PROGRESS.md            ← Stage tracker
├── ARCHITECTURE.md        ← System design
├── DECISIONS.md           ← Design choices and rationale
├── DATA_SOURCES.md        ← Every dataset: source, licence, link
├── LEARNING_NOTES.md      ← ML concepts explained in plain language
├── requirements.txt       ← Python dependencies
├── .gitignore
├── data/
│   ├── raw/               ← Downloaded data (NOT committed — see .gitignore)
│   ├── processed/         ← Derived rasters (NOT committed)
│   └── tables/            ← Feature tables as small CSVs (committed)
├── notebooks/             ← One Jupyter notebook per stage
├── src/                   ← Reusable Python modules
├── outputs/               ← Maps, GeoJSON, plots, metrics
├── docs/                  ← Leaflet dashboard (GitHub Pages root)
└── reports/               ← Final report and presentation
```

---

## How to Run

### 1. Clone and set up the environment
```bash
git clone https://github.com/YOUR_USERNAME/checkdam-siting.git
cd checkdam-siting
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Run the full Stage 1b pipeline (synthetic data, no downloads needed)
```bash
python -m src.run_pipeline --config config.yaml
```
Runs data generation, hard constraints, AHP scoring, spatial CV (`RF`, `XGBoost`), comparison & scenario sensitivity, agreement map, multi-objective optimization, and dashboard export (~60s).

### 3. View the dashboard
See **Interactive Dashboard (Local & GitHub Pages)** below (`python -m http.server 8000 --directory docs`).

---

## Stage 1b Results (SYNTHETIC - pipeline test, not a real finding)

> **Warning:** All numbers below come from synthetic v2 data (`563` post-constraint sites, `8` spatial blocks, `30%` calibrated prevalence). They test pipeline mechanics only — **not real-world findings**.

| Method | AUC-ROC (mean ± std) | PR-AUC (mean ± std) | Precision@top-10% | Precision@top-20% | Pooled AUC-ROC |
|---|---|---|---|---|---|
| AHP-only | 0.753 ± 0.085 | 0.594 ± 0.103 | 0.629 ± 0.162 | 0.602 ± 0.102 | 0.741 |
| RF ML-only | 0.734 ± 0.059 | 0.537 ± 0.096 | 0.562 ± 0.179 | 0.504 ± 0.076 | 0.743 |
| XGB ML-only | 0.743 ± 0.058 | 0.547 ± 0.098 | 0.541 ± 0.139 | 0.546 ± 0.085 | 0.743 |
| RF + ahp_score | 0.765 ± 0.065 | 0.596 ± 0.085 | 0.647 ± 0.115 | 0.572 ± 0.095 | 0.767 |
| XGB + ahp_score | 0.741 ± 0.057 | 0.552 ± 0.092 | 0.532 ± 0.150 | 0.565 ± 0.107 | 0.741 |

- **Agreement (`top 30%`, `rf_ml_only`):** `both_high` = 104 sites (`0.6538` positive rate, 95% Wilson CI `[0.5584, 0.7383]`), Spearman `rho = 0.5123`, Cohen's `kappa = 0.4504`.
- **Optimization:** `624` `(site, height)` variants → `22` Pareto Front-1 sites, `4` robust sites (`1143`, `2137`, `2014`, `420`).

---

## Stages

| Stage | Goal | Status |
|-------|------|--------|
| 0 | Setup: repo, environment, skeleton | ✅ Done |
| 1 | ML warm-up on synthetic data | ✅ Done |
| 1b | Pipeline refactor (AHP + ML + Agreement + Pareto + Dashboard) | ✅ Done (synthetic) |
| 2 | Study area selection & data collection | ⬜ Next |
| 3 | Terrain processing (DEM → slope, TWI, streams) | ⬜ Not started |
| 4 | Candidate pixels & feature table | ⬜ Not started |
| 5 | Labels (positives & negatives) | ⬜ Not started |
| 6 | Real modelling (AHP baseline vs RF vs XGBoost) | ⬜ Not started |
| 7 | Optimization (DEM volume, Pareto front) | ⬜ Not started |
| 8 | Dashboard (switch `docs/config.json` to real data) | ⬜ Not started |
| 9 | Evaluation & report (`reports/REPORT_OUTLINE.md`) | ⬜ Not started |

---

## Tech Stack

| Area | Tool |
|------|------|
| Language | Python 3.11+ |
| GIS | rasterio, geopandas, shapely, pysheds, QGIS |
| ML | scikit-learn, xgboost, shap |
| Optimization | pymoo (NSGA-II) |
| Notebooks | Jupyter |
| Dashboard | HTML + CSS + JS + Leaflet |
| Version control | Git + GitHub, GitHub Pages |

---

## Limitations (Honest Assessment)

- Labels are *built* sites, not proven *optimal* sites — the model learns what has been built, not what is best.
- Construction cost is a **proxy** (slope × distance to road), not a real cost estimate.
- No field validation has been done.
- The study is limited to one small sub-watershed.

---

## Interactive Dashboard (Local & GitHub Pages)

The static Leaflet dashboard lives in `docs/` and reads pre-computed GeoJSON and JSON files from `docs/data/` (exported by `src/dashboard_export.py`).

### Run Locally
```bash
# 1. Refresh dashboard data from outputs/ (optional if already exported)
python -m src.dashboard_export

# 2. Serve docs/ locally (do not open index.html via file:// because fetch() requires HTTP)
python -m http.server 8000 --directory docs
```
Then open `http://localhost:8000` in your browser.

### Enable GitHub Pages
1. Push your branch/changes to GitHub.
2. Open your repository on GitHub -> **Settings** -> **Pages**.
3. Under **Build and deployment -> Source**, select **Deploy from a branch**.
4. Select your branch and set the folder to **`/docs`**, then click **Save**.
5. When real data replaces synthetic data in later stages, set `{"synthetic_banner": false}` in `docs/config.json`.

---

## Future Work

- Extend the pipeline to **farm ponds** and **percolation tanks** (different models, different labels).
- Incorporate real cost estimates from Karnataka DWMS.
- Add seasonal rainfall variability using CHIRPS time series.
- Field-validate the top-recommended sites.

---

*Project by: [Your Name] | [Institution] | [Year]*
