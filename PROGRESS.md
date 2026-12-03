# PROGRESS.md — Stage Tracker

> Update this file at the end of every stage.
> Format: what was done, what decisions were made, what comes next.

---

## Current Stage: 0 — Setup ✅

**Date completed:** 2026-10-16  
**Verified:** `setup_stage0.py` ran cleanly; all 4 src modules import correctly.

### What was done
- Created repository skeleton with all folders and documentation files.
- Wrote `README.md`, `ARCHITECTURE.md`, `DECISIONS.md`, `DATA_SOURCES.md`, `LEARNING_NOTES.md`.
- Created `requirements.txt` with all needed packages.
- Created `.gitignore` to exclude raw rasters, credentials, and large files.
- Created `data/tables/synthetic_checkdam_features.csv` — a synthetic dataset for Stage 1 warm-up.
- Created placeholder `docs/index.html` for the Leaflet dashboard.
- Created `src/` module stubs for preprocessing, ML, and optimization.

### Decisions made
- See `DECISIONS.md` for all rationale.

### What comes next (Stage 1)
- Open `notebooks/stage1_ml_warmup.ipynb`.
- Load the synthetic CSV and explore it (shape, columns, statistics, class balance).
- Train a Random Forest and XGBoost model.
- Implement spatial block cross-validation.
- Plot feature importances and SHAP values.
- Record AUC-ROC, precision, recall.
- Write what you learned in `LEARNING_NOTES.md`.

---

## Stage 1 — ML Warm-up ✅

**Date completed:** 2026-10-16

### What was done
- Loaded `synthetic_checkdam_features.csv` (1000 rows, 13 columns, 25% positive class).
- Ran spatial block leave-one-out cross-validation (5 blocks) for both RF and XGBoost.
- Trained final models on all data; computed SHAP values and feature importances.
- Compared AHP baseline vs ML on same dataset.
- Scored all 1000 candidates; saved to `outputs/stage1_all_candidates_scored.csv`.
- Output plots: `stage1_feature_distributions.png`, `stage1_feature_importance.png`, `stage1_shap_summary.png`.

### Key metrics achieved (spatial block CV — mean across 5 blocks)
| Metric | Random Forest | XGBoost | AHP Baseline |
|--------|:------------:|:-------:|:------------:|
| AUC-ROC | **0.992** | **0.993** | 0.921 |
| Precision | 0.911 | 0.924 | 0.325 |
| Recall | 0.933 | 0.933 | 0.996 |
| F1 | 0.921 | 0.928 | 0.491 |

> Note: high AUC on synthetic data is expected — distributions were designed to be separable.
> Real data AUC will be lower. The workflow and spatial CV setup are what matter here.

### Top feature importances (Random Forest)
| Rank | Feature | Importance |
|------|---------|------------|
| 1 | `slope_deg` | 0.265 |
| 2 | `dist_to_road_m` | 0.205 |
| 3 | `flow_accum` | 0.193 |
| 4 | `twi` | 0.112 |
| 5 | `stream_order` | 0.088 |

### What I learned
*(answer the prompts in LEARNING_NOTES.md in your own words)*

### What comes next (Stage 2)
- Select the sub-watershed study area.
- Register for Google Earth Engine if not done.
- Identify and download all data layers (DEM, LULC, rainfall, soil, geology, roads, dam points).
- Populate `DATA_SOURCES.md` with real entries.

---

## Stage 1b — Pipeline Refactor (AHP + ML Hybrid) 🟡 In Progress

**Branch:** `stage-1b-pipeline-refactor`
**Focus:** Synthetic v2 generation, hard constraints funnel, eigenvector AHP, spatial CV ML models, agreement mapping, and multi-objective optimization ranking.

### Step 0: Audit & Synthetic Data v2 ✅
- Audited Stage 1 v1 synthetic generator: confirmed that class-conditional feature separation and direct alignment with AHP criteria caused circularity and artificially inflated AUC (>0.99).
- Documented findings in `DECISIONS.md` (D-09) and concepts in `LEARNING_NOTES.md`.
- Implemented `generate_synthetic_dataset_v2()` in `src/generate_synthetic.py`:
  - 3,000 candidate stream sites across 8 contiguous geographic spatial blocks.
  - 21 columns including coordinates, terrain, hydrology, soil, geology, land use, and infrastructure distances.
  - Latent data-generating process incorporating an unobserved geotechnical/subsurface factor ($u \sim \mathcal{N}(0, 1)$) and logistic noise to cap achievable model AUC at ~0.75–0.90.
  - Preserved original v1 file `data/tables/synthetic_checkdam_features.csv` intact; generated new table `data/tables/synthetic_checkdam_candidates_v2.csv`.
- Status: SYNTHETIC - pipeline test, not a real finding.

### Step 1: Hard Constraints & Candidate Filtering ✅
- Implemented `apply_hard_constraints()` in `src/constraints.py`.
- Formulated 7 strict engineering/environmental rules with thresholds configured in `config.yaml` (marked assumed expert-style judgement; literature support UNVERIFIED).
- Evaluated against 3,000 synthetic v2 raw sites:
  - 563 sites passed all constraints (18.8% survival rate).
  - Preserved 331 positive labels (58.8% positive class balance among passed candidates).
  - 566 positives removed from unfeasible terrain (primarily sub-1.0 km² catchments and steep slopes).
- Generated output candidate table: `data/tables/candidates_v2.csv`.
- Generated audit table: `outputs/stage1b_constraint_funnel.csv`.
- Added unit tests for hand-made rows verifying each rule independently.
- Status: SYNTHETIC - pipeline test, not a real finding.

### Step 2: AHP Scoring with Eigenvector Weights & CR Verification ✅
- Implemented `src/ahp.py` with `AHPScorer` and `compute_eigenvector_weights()`.
- Built an 8-factor pairwise comparison matrix loaded from `config.yaml`:
  - Principal eigenvalue $\lambda_{\max} = 8.0961$.
  - Consistency Ratio $CR = 0.0097 < 0.10$ (fully consistent, passes Saaty's criterion).
  - Derived priority weights: slope (23.5%), flow accumulation (23.5%), TWI (14.0%), rainfall (14.0%), soil (8.2%), lithology (8.2%), cropland upstream (5.1%), road distance (3.4%).
- Converted continuous features to physical [0, 1] fit scores and scaled `ahp_score` to [0, 100].
- Added unit tests verifying:
  - Exact eigenvector weight normalization and CR computation.
  - Exception raised loudly when evaluating an inconsistent matrix.
  - Zero label usage: `ahp_score` executes cleanly when `label` column is removed.
  - Output candidate file with AHP score saved to `data/tables/candidates_v2_ahp.csv`.
  - AHP score distribution: Min: 41.66, Median: 61.60, Max: 78.23, Mean: 61.47.
- Status: SYNTHETIC - pipeline test, not a real finding.

### Step 3: ML-Only Models with Spatial Cross-Validation ✅
- Implemented `run_spatial_block_cv()` and `run_step3_ml_only()` in `src/ml_model.py`.
- Trained Random Forest and XGBoost across 8 spatial blocks (leave-one-block-out CV):
  - Strictly excluded `ahp_score` from features (ML-only baseline).
  - One-hot encoded categorical variables (`lulc_class`, `soil_texture`, `lithology`) fitted exclusively on training folds.
  - Handled class imbalance using `class_weight="balanced"` (RF) and dynamically calculated `scale_pos_weight` (XGBoost).
  - Selected decision threshold on the training fold by maximizing F1 score, then applied to the held-out test block.
  - Note: These F1-tuned-threshold metrics are *tuned on training predictions - NOT used for method comparison*. Full comparative benchmarking across models using standardized thresholding rules is reserved for Step 5.
- Out-of-fold spatial CV performance (mean ± std across 8 blocks):
  - **Random Forest (ML-only):**
    - AUC-ROC: **0.736 ± 0.061**
    - PR-AUC: **0.782 ± 0.082**
    - Precision: **0.734 ± 0.062**
    - Recall: **0.754 ± 0.135**
    - F1: **0.739 ± 0.079**
  - **XGBoost (ML-only):**
    - AUC-ROC: **0.721 ± 0.049**
    - PR-AUC: **0.766 ± 0.075**
    - Precision: **0.725 ± 0.081**
    - Recall: **0.725 ± 0.114**
    - F1: **0.720 ± 0.075**
- Exported out-of-fold predicted probabilities for every candidate site to `outputs/stage1b_oof_ml_only.csv`.
- Exported per-block class counts to `outputs/stage1b_block_class_counts.csv`.
- Exported per-fold CV metrics to `outputs/stage1b_cv_ml_only.csv`.
- Generated SHAP summary plot at `outputs/stage1b_shap_summary.png`.
- Documented unverified literature and guidelines in `docs/CITATIONS_TO_VERIFY.md` and recorded Decision D-13 (feature double-counting audit) in `DECISIONS.md`.
- Added unit tests verifying:
  - Complete block and site disjointness between train and test sets in all folds.
  - Validity and bounds of out-of-fold probability predictions.
  - Integrity of per-block counts, per-fold CV table, SHAP plot, and citations registry.
- Status: SYNTHETIC - pipeline test, not a real finding.

### Step 4: Method A — ML with ahp_score as Feature ✅
- Implemented `run_step4_ml_ahp()` in `src/ml_model.py`.
- Evaluated Random Forest and XGBoost across the exact same 8 spatial folds and hyperparameters, with `ahp_score` included as an additional feature.
- Out-of-fold spatial CV performance (mean ± std across 8 blocks):
  - **Random Forest (+ AHP score):**
    - AUC-ROC: **0.754 $\pm$ 0.044** (up from 0.736 in ML-only)
    - PR-AUC: **0.787 $\pm$ 0.072** (up from 0.782 in ML-only)
    - Precision: **0.732 $\pm$ 0.090**
    - Recall: **0.782 $\pm$ 0.125**
    - F1: **0.749 $\pm$ 0.078**
  - **XGBoost (+ AHP score):**
    - AUC-ROC: **0.720 $\pm$ 0.026** (vs 0.721 in ML-only)
    - PR-AUC: **0.752 $\pm$ 0.063** (vs 0.766 in ML-only)
    - Precision: **0.719 $\pm$ 0.081**
    - Recall: **0.738 $\pm$ 0.100**
    - F1: **0.725 $\pm$ 0.073**
- Exported OOF predictions to `outputs/stage1b_oof_ml_ahp.csv` and CV metrics to `outputs/stage1b_cv_ml_ahp.csv`.
- Added unit tests in `tests/test_stage1b.py` verifying file creation, bounds, and metrics schema.
- Documented Decision D-14 in `DECISIONS.md`.
- Status: SYNTHETIC - pipeline test, not a real finding.

### Step 5: Standardized 5-Method Comparison Benchmark ✅
- Implemented `src/evaluation.py` to benchmark all five suitability approaches across the exact same 8 spatial blocks and 563 candidate sites:
  1. `AHP-only`: Eigenvector composite score [0, 100] (no model training)
  2. `RF ML-only`: Random Forest strictly without AHP feature
  3. `XGB ML-only`: XGBoost strictly without AHP feature
  4. `RF + ahp_score`: Method A — Random Forest with `ahp_score` feature
  5. `XGB + ahp_score`: Method A — XGBoost with `ahp_score` feature
- Standardized Threshold Rule:
  - Eliminated arbitrary 0.50 cutoffs and threshold-tuning leakage.
  - In each held-out fold, classified the top $p\%$ of candidate sites by score, where $p$ is the actual positive prevalence of the training folds ($k_{\text{top}} = \text{round}(p_{\text{train}} \times n_{\text{test}})$).
- Out-of-fold spatial CV performance summary (mean ± std across 8 blocks):
  | Method | AUC-ROC (mean ± std) | PR-AUC (mean ± std) | Precision (mean ± std) | Recall (mean ± std) | F1 (mean ± std) | Pooled AUC-ROC | Pooled PR-AUC | Pooled F1 |
  | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
  | **AHP-only** | 0.720 ± 0.064 | 0.776 ± 0.073 | 0.712 ± 0.119 | 0.711 ± 0.075 | 0.706 ± 0.080 | 0.716 | 0.771 | 0.707 |
  | **RF ML-only** | 0.736 ± 0.061 | 0.783 ± 0.082 | 0.720 ± 0.096 | 0.721 ± 0.051 | 0.715 ± 0.039 | 0.737 | 0.779 | 0.716 |
  | **XGB ML-only** | 0.721 ± 0.049 | 0.766 ± 0.075 | 0.723 ± 0.105 | 0.722 ± 0.045 | 0.718 ± 0.051 | 0.725 | 0.762 | 0.719 |
  | **RF + ahp_score** | **0.754 ± 0.044** | **0.788 ± 0.072** | **0.735 ± 0.103** | **0.735 ± 0.037** | **0.730 ± 0.043** | **0.753** | **0.784** | **0.731** |
  | **XGB + ahp_score** | 0.720 ± 0.026 | 0.751 ± 0.062 | 0.743 ± 0.100 | 0.743 ± 0.041 | 0.738 ± 0.043 | 0.721 | 0.745 | 0.740 |
- Paired comparison results:
  - Random Forest: Mean $\Delta$AUC = `+0.0175`, improved in `6 / 8` folds.
  - XGBoost: Mean $\Delta$AUC = `-0.0017`, improved in `2 / 8` folds.
  - Fold-to-fold standard deviation (0.044 to 0.064) exceeds the magnitude of the delta, indicating geographic variability dominates feature variations.
- Exported artifacts:
  - `outputs/stage1b_comparison_table.csv` & `outputs/stage1b_comparison_table.md`
  - `outputs/stage1b_per_fold_metrics.csv`
  - `outputs/stage1b_roc_pr_curves.png` (ROC and PR curves for all 5 methods with prevalence baseline)
  - `outputs/stage1b_comparison_notes.md` (plain-language scientific interpretation)
- Documented Decision D-15 in `DECISIONS.md`.
- Status: SYNTHETIC - pipeline test, not a real finding.

### Step 5b: Synthetic Sensitivity Scenarios (Aligned vs Misaligned) ✅
- Added `scenario` parameter (`"ahp_aligned"` vs `"ahp_misaligned"`) to `src/generate_synthetic.py` and `config.yaml`.
  - Main synthetic candidate datasets (`candidates_v2.csv`, `candidates_v2_ahp.csv`) remain completely untouched.
  - In `ahp_aligned`, terrain slope and drainage area dominate ground truth suitability (matching AHP priorities).
  - In `ahp_misaligned`, rainfall and lithology dominate ground truth suitability, while slope has minor influence. The latent unobserved factor is preserved in both.
- Benchmarked all 5 suitability methods across both scenarios using 8-fold spatial block cross-validation:
  | Scenario | Method | AUC-ROC (mean ± std) | PR-AUC (mean ± std) | Pooled AUC-ROC | Pooled PR-AUC |
  | :--- | :--- | :---: | :---: | :---: | :---: |
  | **ahp_aligned** | AHP-only | 0.720 ± 0.064 | 0.776 ± 0.073 | 0.716 | 0.771 |
  | ahp_aligned | RF ML-only | 0.736 ± 0.061 | 0.782 ± 0.082 | 0.737 | 0.779 |
  | ahp_aligned | XGB ML-only | 0.721 ± 0.049 | 0.766 ± 0.075 | 0.725 | 0.762 |
  | ahp_aligned | RF + ahp_score | **0.754 ± 0.044** | **0.787 ± 0.072** | **0.753** | **0.785** |
  | ahp_aligned | XGB + ahp_score | 0.720 ± 0.026 | 0.752 ± 0.063 | 0.721 | 0.745 |
  | **ahp_misaligned** | AHP-only | 0.670 ± 0.055 | 0.785 ± 0.086 | 0.663 | 0.778 |
  | ahp_misaligned | RF ML-only | **0.732 ± 0.061** | 0.830 ± 0.081 | **0.753** | 0.835 |
  | ahp_misaligned | XGB ML-only | 0.714 ± 0.061 | 0.813 ± 0.084 | 0.734 | 0.821 |
  | ahp_misaligned | RF + ahp_score | 0.735 ± 0.045 | **0.835 ± 0.080** | 0.752 | **0.842** |
  | ahp_misaligned | XGB + ahp_score | 0.721 ± 0.061 | 0.812 ± 0.086 | 0.738 | 0.817 |
- Key Finding:
  - When expert rules align with physical terrain reality, AHP provides a valuable inductive bias (+0.018 AUC).
  - When expert rules misjudge terrain reality, AHP-only discrimination degrades significantly (AUC drops from 0.720 to 0.670), whereas machine learning algorithms dynamically adapt to the empirical training patterns (RF ML-only achieves 0.732 / pooled 0.753).
  - Demonstrates why empirical validation on real data in Stage 6 is the true test: the optimal method depends on whether expert weights accurately reflect the study basin.
- Exported artifacts:
  - `outputs/stage1b_scenario_comparison.csv`
  - `outputs/stage1b_scenario_comparison.md`
  - `outputs/stage1b_scenario_notes.md`
- Documented Decision D-16 in `DECISIONS.md`.
- Status: SYNTHETIC - pipeline test, not a real finding.

### Step 5c: Prevalence Calibration and Consistency ✅

> **Note:** All earlier Stage 1b metric numbers (Steps 1–5b) are **superseded** by this recalibration. Archive of pre-calibration outputs is at `outputs/archive_prevalence_v1/`.

**Date completed:** 2026-11-30

**What was done:**
- Diagnosed why post-constraint positive rate had drifted from 36.6% (Step 1) to 58.8% (Step 5b): signal boosting after Step 0 (coefficients increased) inflated the rate; the intercept (-1.8) was not adjusted at that time. Misaligned scenario also had a different base rate (65.4%), breaking cross-scenario fairness.
- Added `synthetic_v2.target_positive_rate = 0.30` to `config.yaml` (ASSUMPTION - verify: in real data, check dams are a small share of stream candidates).
- Binary-searched separate intercepts for each scenario so both reach ~30% post-constraint prevalence:
  - `intercept_ahp_aligned = -3.8252`
  - `intercept_ahp_misaligned = -4.4294`
- Archived old outputs to `outputs/archive_prevalence_v1/` (candidates, AHP file, block counts, comparison tables, scenario files, shap plot).
- Re-ran full pipeline: generate → constraints → AHP → Step 3 (ML-only) → Step 4 (ML+AHP) → Step 5 (comparison) → Step 5b (scenarios).
- Added `Precision@top-10%`, `Recall@top-10%`, `Precision@top-20%`, `Recall@top-20%` to comparison table.
- Rewrote `comparison_notes.md` and `scenario_notes.md` with careful language (no method called "better" unless delta > fold-to-fold std).
- Saved SHA-256 of `candidates_v2_ahp.csv` → `outputs/stage1b_main_dataset_hash.txt`.
- Added tests: hash stability, scenario flag isolation, agreement class assignment (hand-made), every site gets one class, GeoJSON bbox check.

**Prevalence numbers (SYNTHETIC - pipeline test, not a real finding):**
| Dataset | n | Positives | Rate |
| :--- | ---: | ---: | :---: |
| Raw v2 (3 000 sites, ahp_aligned) | 3000 | 436 | 0.1453 |
| Post-constraint candidates (ahp_aligned) | 563 | 169 | 0.3002 |
| Post-constraint candidates (ahp_misaligned) | 563 | 168 | 0.2984 |
| Old pre-5c post-constraint rate | — | — | 0.588 |

**Updated comparison table (5 methods, 8 spatial folds, prevalence=30%) — SYNTHETIC:**
| Method | AUC-ROC (fold-mean ± std) | PR-AUC (fold-mean ± std) | Prec@10% | Prec@20% | F1 top-p% | Pooled AUC-ROC | Pooled PR-AUC |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| AHP-only | 0.753 ± 0.085 | 0.594 ± 0.103 | 0.629 ± 0.162 | 0.602 ± 0.102 | 0.531 ± 0.075 | 0.741 | 0.569 |
| RF ML-only | 0.734 ± 0.059 | 0.537 ± 0.096 | 0.562 ± 0.179 | 0.504 ± 0.076 | 0.495 ± 0.044 | 0.743 | 0.525 |
| XGB ML-only | 0.743 ± 0.058 | 0.547 ± 0.098 | 0.541 ± 0.139 | 0.546 ± 0.085 | 0.520 ± 0.073 | 0.743 | 0.521 |
| RF + ahp_score | 0.765 ± 0.065 | 0.596 ± 0.085 | 0.647 ± 0.115 | 0.572 ± 0.095 | 0.566 ± 0.074 | 0.767 | 0.577 |
| XGB + ahp_score | 0.741 ± 0.057 | 0.552 ± 0.092 | 0.532 ± 0.150 | 0.565 ± 0.107 | 0.495 ± 0.067 | 0.741 | 0.521 |

Paired delta RF: Mean +0.0303, improved 7/8 folds. **Delta < fold std — not called "better".**
Paired delta XGB: Mean -0.0018, improved 5/8 folds. **Delta < fold std — not called "better".**

**Exported artifacts:**
- `data/tables/candidates_v2.csv` (563 candidates, 169 positives, rate=0.3002)
- `data/tables/candidates_v2_ahp.csv` (same with ahp_score column)
- `outputs/stage1b_block_class_counts.csv`
- `outputs/stage1b_comparison_table.csv` & `.md` (with new prec@K columns)
- `outputs/stage1b_per_fold_metrics.csv`
- `outputs/stage1b_roc_pr_curves.png`
- `outputs/stage1b_comparison_notes.md` (data-driven, no method called "better" without evidence)
- `outputs/stage1b_scenario_comparison.csv` & `.md`
- `outputs/stage1b_scenario_notes.md` (data-driven rewrite)
- `outputs/stage1b_main_dataset_hash.txt` (SHA-256)
- `outputs/archive_prevalence_v1/` (pre-calibration archive)

Documented Decisions D-17 and D-18 in `DECISIONS.md`.
Status: SYNTHETIC - pipeline test, not a real finding.

---

### Step 6: AHP/ML Agreement Map ✅

**Date completed:** 2026-11-30

**What was done:**
- Implemented `src/agreement.py` computing 4 agreement classes (both_high, ml_only_high, ahp_only_high, both_low) using top-X% threshold (default 30%).
- ML score source: `rf_ml_only` out-of-fold probability (config: `agreement.ml_source`). Using ML-only model keeps AHP and ML signals fully independent.
- Computed Spearman correlation and Cohen's kappa between top-X% by AHP vs top-X% by ML.
- Per-class: count, share, positive-label rate, lift (class rate / overall rate).
- Sensitivity table for X = 20%, 30%, 40%.
- Outputs: `stage1b_agreement_sites.csv`, `field_verification.csv`, `docs/data/agreement_sites.geojson` ([lon, lat] order), `stage1b_agreement_map.png`, `stage1b_agreement_sensitivity.csv`.

Documented Decisions D-18 in `DECISIONS.md`.
Status: SYNTHETIC - pipeline test, not a real finding.

---

### Step 6b: Corrections and Extra Analysis ✅

**Date completed:** 2026-11-30

**What was done:**
- Fixed `outputs/stage1b_scenario_notes.md`: corrected the AHP drop interpretation to "suggestive, not established" (since 0.075 < fold std 0.085–0.101), replaced vague ML stability wording with actual RF/XGB ML-only fold-mean ± std numbers, and reported exact `ahp_misaligned` prevalence (`168/563 = 0.2984`).
- Added `outputs/stage1b_scenario_paired_gap.csv`: per-fold `(AHP-only - RF ML-only)` and `(AHP-only - XGB ML-only)` AUC gaps across both scenarios with mean gap and fold counts.
- Added `outputs/stage1b_single_vs_agreement.csv` and `.md` comparing top-X% by AHP alone, top-X% by ML alone, and `both_high` for X = 20%, 30%, 40% (noting agreement trades recall for precision).
- Added 95% Wilson score confidence intervals to agreement tables and `stage1b_agreement_sensitivity.csv`, with a spatial-correlation uncertainty caution.
- Removed speculative wording from `outputs/stage1b_agreement_summary.md` and replaced it with neutral descriptions and Wilson CIs.
- Updated `docs/CITATIONS_TO_VERIFY.md` (C-07 and C-08 reworded to "no source - arbitrary synthetic/assumed value") and documented D-19 in `DECISIONS.md`.

Status: SYNTHETIC - pipeline test, not a real finding.

---

### Step 7: Multi-Objective Optimization Ranking ✅

**Date completed:** 2026-11-30

**What was done:**
- Implemented SCS Curve Number runoff estimation in `src/hydrology.py` (`compute_scs_cn`, `compute_runoff_volume_m3`), with all parameters in `config.yaml` (`hydrology:`) marked `ASSUMPTION - verify`.
- Implemented `src/optimization.py`: evaluates 104 `both_high` sites × 6 dam heights (`1.5, 2.0, 2.5, 3.0, 3.5, 4.0` m) = 624 `(site, height)` variants.
- Computed 3 objectives (`effective_storage_m3`, unitless `cost_proxy`, `submerged_ha`), 3 min-max weighted score presets (`balanced`, `water_first`, `low_cost`), and exact Pareto fronts via `pymoo` `NonDominatedSorting` (99 Front-1 variants; 22 Front-1 sites).
- Exported `outputs/stage1b_ranked_sites.csv`, `outputs/stage1b_top15_ranked_sites.csv` & `.md`, `outputs/stage1b_rank_sensitivity.csv` & `.md`, `outputs/stage1b_optimization_tradeoffs.png`, and `docs/data/ranked_sites.geojson` (`[lon, lat]`).
- Documented objective formulas in `ARCHITECTURE.md` and D-20 in `DECISIONS.md`.
- Added 4 Step 7 unit tests in `tests/test_stage1b.py` (all 20/20 tests passing).

Status: SYNTHETIC - pipeline test, not a real finding.

---

### Step 7b: NSGA-II Validation (Optional) ✅

**Date completed:** 2026-11-30

**What was done:**
- Added `run_nsga2_validation()` to `src/optimization.py` (`--run-nsga2`) running `pymoo` NSGA-II over `(site_index, height_index)` across `pop_sizes = [50, 100]` and `n_gens_list = [40, 80]` from `config.yaml`.
- Exported `outputs/stage1b_nsga2_validation.csv` comparing NSGA-II recovery against the exact brute-force Front 1 (99 variants).
- Documented Decision D-21 in `DECISIONS.md`: for a few hundred variants brute-force is exact and NSGA-II only validates the method; NSGA-II would matter if the decision space were continuous or combinatorial.

Status: SYNTHETIC - pipeline test, not a real finding.

---

### Step 7c: Equal-Size Comparison & Robust Ranking ✅

**Date completed:** 2026-12-02

**What was done:**
- Added `outputs/stage1b_equal_size_comparison.csv` & `.md` comparing equal-size `n in {61, 104, 140}` selections across AHP alone, ML alone, average percentile rank, and `both_high` with 95% Wilson CIs and spatial-correlation caution.
- Added `n_presets_top10` and `robust` (`pareto_front == 1` and `n_presets_top10 >= 2`) to `outputs/stage1b_ranked_sites.csv`, and exported `outputs/stage1b_robust_sites.csv`.
- Added normalized `[0, 1]` objective columns (`obj_storage_good`, `obj_cost_good`, `obj_submerged_good`) to `outputs/stage1b_ranked_sites.csv` and `docs/data/ranked_sites.geojson`, plus unit test verifying exact linear preset reproduction.
- Generated `outputs/stage1b_best_height_histogram.png` and documented D-22 in `DECISIONS.md` (preset overlap, NSGA-II pop=50 cap & eval count, extreme-height clustering limitation, and DEM-based reservoir volume requirement for real data).

Status: SYNTHETIC - pipeline test, not a real finding.

---

### Step 8: Interactive Leaflet Dashboard ✅

**Date completed:** 2026-12-02

**What was done:**
- Updated `src/dashboard_export.py` to export `docs/data/agreement_sites.geojson`, `docs/data/ranked_sites.geojson`, `docs/data/summary.json` (copied directly from `outputs/*.csv`), and copy diagnostic plots to `docs/img/`.
- Built responsive dark-mode Leaflet 1.9.4 dashboard (`docs/index.html`, `docs/styles.css`, `docs/app.js`, `docs/config.json`) with colour-blind-safe agreement palette, Pareto Front-1 rings, robust site outlines, class/score/Pareto/robust filters, live priority sliders & presets, site details with `obj_*_good` bars, Results & Validation tab, CSV download, persistent synthetic banner, and mobile bottom-sheet support.
- Added `tests/test_dashboard_data.py` validating GeoJSON schema, finite values, `[lon, lat]` bounding box, and `summary.json` parity with source CSVs.
- Documented local server & GitHub Pages setup in `README.md`.

Status: SYNTHETIC - pipeline test, not a real finding.

---

### Step 8b: Variant-Level Dashboard Ranking ✅

**Date completed:** 2026-12-02

**What was done:**
- Updated `src/optimization.py` so each preset (`balanced`, `water_first`, `low_cost`) ranks sites using **its own best `(site, height)` variant**, rather than evaluating all presets on `balanced`'s pre-selected variant.
- Exported `outputs/stage1b_variants.csv` (624 variants) and `docs/data/variants.json`.
- Updated `docs/app.js` and `docs/index.html` so priority sliders dynamically select each site's highest-scoring variant, display the chosen dam height, and draw Pareto Front-1 rings only when the chosen variant is on Front 1.
- Added Step 8b tests in `tests/test_stage1b.py` and `tests/test_dashboard_data.py` verifying preset score reproduction and exact Python-vs-browser top-15 parity for all three presets.

Status: SYNTHETIC - pipeline test, not a real finding.

---

### Step 9: Documentation, Reproducibility & Release ✅

**Date completed:** 2026-12-02

**What was done:**
- Created `src/run_pipeline.py` (`python -m src.run_pipeline --config config.yaml`) running the full Stage 1b pipeline end-to-end (~58s).
- Updated `requirements.txt` (`tabulate>=0.9`, `pytest>=7.4`) and verified zero hardcoded `C:\Users\...` paths across code, docs, and config.
- Created `docs/LIMITATIONS.md`, `docs/REAL_DATA_CHECKLIST.md`, and `reports/REPORT_OUTLINE.md`.
- Updated `README.md`, `ARCHITECTURE.md`, `DECISIONS.md` (closing summary D-09–D-22), `LEARNING_NOTES.md`, and `DATA_SOURCES.md`.
- Verified clean-clone reproducibility in a temporary directory with a fresh venv, `pip install -r requirements.txt`, `pytest`, and `python -m src.run_pipeline --config config.yaml`.

Status: SYNTHETIC - pipeline test, not a real finding.

---

## Stage 2 — Study Area & Data Collection 🟡 In Progress

### Step 1: Real-Data Config, `.gitignore`, Libraries & AOI Guard ✅

**Date completed:** 2026-12-03

**What was done:**
- Added `real:` section to `config.yaml` (`EPSG:32643`, `aoi_polygon_path`, `pour_point_lon/lat: null`, `aoi_buffer_m: 1000`, `stream_threshold_km2: 0.5`, `candidate_spacing_m: 100`).
- Updated `.gitignore` to exclude `data/real/raw/` and `data/real/processed/` while keeping `data/real/tables/` tracked.
- Added `pyproj>=3.6` and `requests>=2.31` to `requirements.txt` and installed geospatial dependencies (`rasterio`, `geopandas`, `shapely`, `pysheds`, `pyproj`, `requests`) in `venv`.
- Created `src/real/setup_check.py` and `tests/test_stage2_step1.py`. Stopped as required because neither `data/real/raw/manual/aoi.geojson` nor `pour_point_lon/lat` is set yet.

Documented Decision D-23 in `DECISIONS.md`.

### Step 2: Open-Data Download (`src/real/download_data.py`) ✅

**Date completed:** 2026-12-03

**What was done:**
- Set pour point (`77.719462, 13.666319`) and download parameters in `config.yaml`.
- Downloaded, clipped, and reprojected to `EPSG:32643`: Copernicus GLO-30 DEM (`dem_utm.tif`), ESA WorldCover 2021 v200 (`worldcover_utm.tif`), and OSM roads (1,681) + settlements (284).
- CHIRPS v2.0 annual URL returned HTTP 404; created `data/real/raw/manual/rainfall_mean_mm.txt` placeholder.
- Documented manual soil/lithology sources in `DATA_SOURCES.md` and recorded provenance + SHA-256 + `licence: UNVERIFIED` in `data/real/DATA_LOG.md`.

Documented Decision D-24 in `DECISIONS.md`.

---

## Stage 3 — Terrain Processing ⬜

**Date completed:** —

*(fill in)*

---

## Stage 4 — Candidates & Feature Table ⬜

**Date completed:** —

*(fill in)*

---

## Stage 5 — Labels ⬜

**Date completed:** —

*(fill in)*

---

## Stage 6 — Real Modelling ⬜

**Date completed:** —

*(fill in)*

---

## Stage 7 — Optimization ⬜

**Date completed:** —

*(fill in)*

---

## Stage 8 — Dashboard ⬜

**Date completed:** —

*(fill in)*

---

## Stage 9 — Evaluation & Report ⬜

**Date completed:** —

*(fill in)*
