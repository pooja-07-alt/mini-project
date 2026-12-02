# ARCHITECTURE.md — System Design

> Keep this file current. Update it whenever the design changes.
> Last updated: Stage 1b Pipeline Refactor (2026-11-19)

---

## Overview

This system identifies optimal check dam locations in a Karnataka sub-watershed using an integrated AHP + ML hybrid pipeline:

```
RAW STREAM PIXELS → HARD CONSTRAINTS FILTERING → CANDIDATE SITES
  ├── AHP SCORER (eigenvector weights, CR < 0.10, no labels)
  └── ML SUITABILITY (Random Forest & XGBoost, spatial block CV)
        → COMPARISON TABLE & ROC/PR CURVES
        → AHP/ML AGREEMENT MAPPING (both_high, ml_only, ahp_only, both_low)
        → MULTI-OBJECTIVE OPTIMIZATION (storage, cost proxy, cropland submergence)
        → STATIC INTERACTIVE DASHBOARD (Leaflet)
```

All heavy processing (ML, optimization) runs **offline in Python**. The dashboard only reads pre-computed GeoJSON — no backend server is needed.

---

## Full Architecture Diagram

```
┌────────────────────────────────────────────────────────────────┐
│ 1. DATA ACQUISITION                                            │
│ Google Earth Engine · Bhuvan · India-WRIS · KSNDMC · OSM       │
│ (DEM, LULC, NDVI, rainfall, soil, geology, roads, dam points)  │
└──────────────────────────────┬─────────────────────────────────┘
                               ▼
┌────────────────────────────────────────────────────────────────┐
│ 2. GEOSPATIAL PREPROCESSING (QGIS + Python)                    │
│ Clip to study area · reproject to UTM Zone 43N                 │
│ Resample all rasters to common 30m grid                        │
│ Derive: slope, aspect, streams, flow accumulation, TWI         │
└──────────────────────────────┬─────────────────────────────────┘
                               ▼
┌────────────────────────────────────────────────────────────────┐
│ 3. FEATURE ENGINEERING                                         │
│ Candidate stream pixels (stream order 1–3)                     │
│ Extract all layer values per pixel → one flat table            │
│ Same column schema as synthetic_checkdam_features.csv          │
│ Labels: existing dams = 1, sampled stream pixels = 0           │
└──────────────────────────────┬─────────────────────────────────┘
                               ▼
┌────────────────────────────────────────────────────────────────┐
│ 4. ML SUITABILITY MODEL                                        │
│ Baseline: AHP weighted score (rule-based, explainable)         │
│ Models: Random Forest, XGBoost                                 │
│ Validation: spatial block cross-validation (not random split)  │
│ Explanation: SHAP values per candidate site                    │
│ Output: suitability probability (0–1) per candidate            │
└──────────────────────────────┬─────────────────────────────────┘
                               ▼
┌────────────────────────────────────────────────────────────────┐
│ 5. MULTI-OBJECTIVE OPTIMIZATION (pymoo, NSGA-II)               │
│ Objectives:                                                    │
│   - Maximize estimated water storage (m³)                      │
│   - Minimize cost proxy (slope × distance to road)             │
│   - Minimize submerged cropland area (ha)                      │
│ Constraint: suitability score ≥ 0.60                           │
│ Output: Pareto-optimal sites with lat/long and objective values │
└──────────────────────────────┬─────────────────────────────────┘
                               ▼
┌────────────────────────────────────────────────────────────────┐
│ 6. OUTPUTS + DASHBOARD                                         │
│ GeoJSON of recommended sites (with all feature values + SHAP)  │
│ CSV of Pareto-optimal sites                                    │
│ Static maps (PNG)                                              │
│ Leaflet web dashboard (docs/index.html → GitHub Pages)         │
└────────────────────────────────────────────────────────────────┘
```

---

## Feature Schema

The feature table (both synthetic and real) uses these columns:

| Column | Type | Description |
|--------|------|-------------|
| `site_id` | int | Unique pixel/candidate identifier |
| `slope_deg` | float | Slope in degrees from DEM |
| `flow_accum` | float | Upstream contributing area (pixels) |
| `twi` | float | Topographic Wetness Index = ln(A / tan β) |
| `stream_order` | int | Strahler stream order (1–5) |
| `annual_rainfall_mm` | float | Mean annual rainfall (CHIRPS) |
| `soil_texture_class` | int | Encoded: 1=Sandy, 2=Loamy, 3=Clay |
| `ndvi` | float | NDVI from Sentinel-2 (−1 to 1) |
| `dist_to_road_m` | float | Distance to nearest road (OpenStreetMap) |
| `lulc_class` | int | Land use class (see DATA_SOURCES.md) |
| `geology_permeability` | int | Encoded: 1=Low, 2=Medium, 3=High |
| `label` | int | 1 = existing check dam, 0 = non-dam stream pixel |

---

## Coordinate System

- **Storage and processing:** UTM Zone 43N (EPSG:32643) — metric units, appropriate for Karnataka
- **Dashboard output:** WGS84 (EPSG:4326) — required for Leaflet/GeoJSON

---

## Data Flow Between Modules

```
src/preprocessing.py    ← clips, reprojects, resamples rasters
src/hydrology.py        ← SCS Curve Number runoff estimation (Step 7) + Stage 3 terrain hooks
src/features.py         ← samples rasters to build the feature table
src/ml_model.py         ← AHP baseline, RF, XGBoost, spatial CV, SHAP
src/agreement.py        ← AHP/ML agreement map (Step 6)
src/optimization.py     ← multi-objective site & height ranking (Step 7)
src/dashboard_export.py ← exports GeoJSON/JSON/plots for Leaflet (Step 8)
src/run_pipeline.py     ← end-to-end Stage 1b orchestrator (Step 9)
```

---

## Step 1 Hard Constraints List (`config.yaml` — all `ASSUMPTION - verify`)

| Rule | Config Key(s) | Threshold |
|---|---|---|
| Strahler stream order | `stream_order_min`, `stream_order_max` | `1 <= stream_order <= 3` |
| Terrain slope | `slope_deg_min`, `slope_deg_max` | `1.0 <= slope_deg <= 15.0` deg |
| Catchment area | `min_catchment_area_km2` | `>= 1.0 km2` |
| Valley width | `max_valley_width_m` | `<= 120.0 m` |
| Excluded LULC | `excluded_lulc_classes` | Not `built_up`, `water`, `forest` |
| Settlement buffer | `min_dist_to_settlement_m` | `>= 150.0 m` |
| Protected areas | `exclude_protected_areas` | `protected_area_flag == 0` |

---

## Step 7 Optimization Objective Formulas (with Units & Assumptions)

Evaluated for every `(site, height_m)` variant with `height_m` $\in \{1.5, 2.0, 2.5, 3.0, 3.5, 4.0\}\text{ m}$ (**ASSUMPTION - verify**):

1. **Effective Storage (`effective_storage_m3`, units: $\text{m}^3$, maximize):**
   - Effective slope: $\beta = \text{radians}(\max(\text{slope\_deg}, 0.5^\circ))$
   - Backwater pool length: $L = h / \tan\beta\text{ [m]}$
   - Average reservoir width: $W_{\text{avg}} = 0.5 \cdot (\text{stream\_width\_m} + \text{valley\_width\_m})\text{ [m]}$
   - Reservoir surface area: $A_{\text{res}} = W_{\text{avg}} \cdot L\text{ [m}^2\text{]}$
   - Geometric wedge volume: $V_{\text{geom}} = 0.5 \cdot A_{\text{res}} \cdot h \cdot \eta$, where $\eta = 0.60$ (**ASSUMPTION - verify**)
   - SCS Curve Number runoff cap (`src/hydrology.py`, **ASSUMPTION - verify** on CN table, $I_a/S = 0.20$, `storm_event_fraction = 0.15`, `capture_fraction = 0.25`):
     $$P_{\text{event}} = \text{rainfall\_mm} \times 0.15\text{ [mm]}, \quad S = \frac{25400}{CN} - 254\text{ [mm]}, \quad I_a = 0.20 \cdot S\text{ [mm]}$$
     $$Q = \frac{(P_{\text{event}} - I_a)^2}{P_{\text{event}} - I_a + S}\text{ [mm]} \quad (P_{\text{event}} > I_a), \quad V_{\text{runoff}} = \frac{Q}{1000} \cdot (\text{catchment\_area\_km2} \times 10^6)\text{ [m}^3\text{]}$$
     $$\text{effective\_storage\_m3} = \min(V_{\text{geom}}, V_{\text{runoff}} \times 0.25)\text{ [m}^3\text{]}$$

2. **Cost Proxy (`cost_proxy`, unitless, minimize — never called "cost"):**
   $$\text{cost\_proxy} = (\text{valley\_width\_m} \cdot h) \cdot (1 + 0.05 \cdot \text{slope\_deg}) \cdot (1 + 0.0005 \cdot \text{dist\_to\_road\_m})$$
   (**ASSUMPTION - verify**: relative unitless proxy; coefficients `0.05` and `0.0005` are arbitrary synthetic/assumed values.)

3. **Submerged Cropland (`submerged_ha`, units: $\text{ha}$, minimize):**
   $$\text{submerged\_ha} = \frac{A_{\text{res}} \cdot \text{cropland\_fraction\_upstream}}{10000}\text{ [ha]}$$
   (**ASSUMPTION - verify**: assumes uniform upstream cropland fraction across the inundated pool area.)

---

## Design Principles

1. **Offline-first:** all ML and optimization runs locally; dashboard is static HTML.
2. **Modular:** each `src/` module has one responsibility; notebooks call them.
3. **Reproducible:** all random seeds are fixed; all file paths are relative to project root.
4. **Extensible:** `ml_model.py` accepts a `structure_type` parameter — future farm pond or percolation tank models slot in without rewriting the pipeline.
5. **No invented data:** all values in the synthetic CSV are generated from parameterized statistical distributions (assumed expert-style judgement; literature support UNVERIFIED).

---

## Future Extension Points

| Future feature | Where to add it |
|----------------|----------------|
| Farm pond model | New `FarmPondModel` class in `src/ml_model.py` |
| Percolation tank model | New `PercolationTankModel` class in `src/ml_model.py` |
| Google Earth Engine streaming | New `src/gee_fetch.py` module |
| Real cost estimation | Replace proxy in `src/optimization.py` |
| Field validation upload | New endpoint in a future Flask/FastAPI backend |
