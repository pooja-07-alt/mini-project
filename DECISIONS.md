# DECISIONS.md — Design Choices and Rationale

> Record every significant decision here so future-you and reviewers understand why things are the way they are.
> Format: Decision → Options considered → Choice → Reason

---

## Stage 0 Decisions

---

### D-01: Scope limited to check dams only

**Options considered:**
- A) Check dams + farm ponds + percolation tanks
- B) Check dams only, code extensible for others later

**Choice:** B

**Reason:** Each structure type requires a different ML model, different training labels, and different objective functions for optimization. Building all three correctly in one project multiplies the data labelling problem and the validation burden. For a first ML project, doing one thing well and demonstrating you understand the limitations is far more valuable than three shallow pipelines. Farm ponds and percolation tanks are documented as future work in the README and the code is structured with a `structure_type` parameter to make adding them later straightforward.

---

### D-02: All heavy processing runs offline; dashboard is static HTML

**Options considered:**
- A) Flask/FastAPI backend running ML on demand
- B) Pre-compute everything in Python, export GeoJSON, Leaflet reads files
- C) Streamlit app

**Choice:** B

**Reason:** A backend server requires hosting, authentication, cost, and DevOps knowledge that is out of scope for this project. Streamlit works but cannot be hosted on GitHub Pages for free. Static HTML + Leaflet + pre-computed GeoJSON is the simplest architecture that delivers a real interactive map accessible to anyone with a link, with zero running cost.

---

### D-03: Spatial block cross-validation instead of random split

**Options considered:**
- A) Random 80/20 train/test split
- B) Spatial block cross-validation (split by geographic blocks, not randomly)

**Choice:** B

**Reason:** Neighbouring pixels in a raster have highly correlated feature values (spatial autocorrelation). If you split randomly, your test set contains pixels that are right next to training pixels — the model has effectively "seen" those locations. This gives artificially inflated AUC scores that do not generalize. Spatial CV ensures test blocks are geographically separated from training blocks, giving a realistic estimate of how the model performs on unseen areas. This is standard practice in geospatial ML and is what peer-reviewed reviewers will expect.

---

### D-04: Coordinate system — UTM Zone 43N for processing, WGS84 for output

**Options considered:**
- A) Stay in geographic coordinates (lat/long) throughout
- B) Project to UTM for processing, convert to WGS84 for output

**Choice:** B

**Reason:** Slope, distance, area, and TWI calculations require metric units. Geographic coordinates give meaningless results for these operations because degrees are not equal in length. UTM Zone 43N (EPSG:32643) is the standard projected CRS for Karnataka and most of peninsular India. WGS84 (EPSG:4326) is required by GeoJSON and Leaflet.

---

### D-05: Cost proxy = slope × distance to road (not real cost)

**Options considered:**
- A) Use real construction cost data from Karnataka DWMS tenders
- B) Use a proxy: slope (steeper = harder construction) × distance to road (farther = harder access)

**Choice:** B (initially), with A as future work

**Reason:** Real tender data is not publicly available in a structured form and procuring it would likely take more time than the project allows. The proxy captures the two dominant cost drivers (earthwork difficulty and material transport) in a defensible, reproducible way. The limitation is stated openly in the README and the report.

---

### D-06: NSGA-II for multi-objective optimization

**Options considered:**
- A) Weighted sum of objectives → single score → rank by score
- B) NSGA-II (Non-Dominated Sorting Genetic Algorithm II) via pymoo

**Choice:** B

**Reason:** A weighted sum requires you to decide the relative importance of storage, cost, and submergence — a subjective choice that affects every output. NSGA-II produces a Pareto front: the set of solutions where you genuinely cannot improve one objective without worsening another. This is more honest because it presents the trade-offs to the decision-maker (a water department engineer) rather than hiding them inside weights. pymoo has a clean, well-documented NSGA-II implementation with constraint handling.

---

### D-07: AHP baseline included alongside ML models

**Options considered:**
- A) ML models only
- B) AHP baseline + ML models, compare both

**Choice:** B

**Reason:** An ML model is only meaningful if it beats something simpler. AHP (Analytic Hierarchy Process) is the standard method used by water departments and government agencies for site scoring. Showing that the ML model outperforms AHP (or understanding why it does not) is the core scientific contribution of the project. Without a baseline, you cannot make a credible claim.

---

### D-08: Synthetic dataset for Stage 1 warm-up before real data

**Options considered:**
- A) Start ML directly on real data
- B) First build and validate the entire ML pipeline on a synthetic dataset

**Choice:** B

**Reason:** Real geospatial data requires weeks of acquisition and cleaning. Learning the ML workflow (data loading, class balance, train/test split, spatial CV, SHAP, metrics) on a synthetic dataset with known properties lets you make and correct mistakes on clean data before facing messy real data. When you then apply the same notebook to real data, the bugs are already gone and you can focus on data quality issues.

---

## Stage 1b Decisions (Pipeline Refactor)

---

### D-09: Audit of Stage 1 v1 Synthetic Labels and Redesign for v2

**Audit of v1 Synthetic Label Generation:**
In Stage 1 (`src/generate_synthetic.py` v1), labels were generated through class-conditional sampling:
1. Two separate dictionaries (`pos` for label=1 and `neg` for label=0) drew features from completely separated distributions.
2. For label=1, features were sampled directly around ideal civil engineering/AHP criteria (e.g., slope ~ 8° ± 3°, stream order strictly {1,2,3}, soil texture strictly loamy or clay, low distance to road).
3. For label=0, features were sampled from broader/poorer distributions (e.g., slope ~ 15° ± 7°, stream orders 1–5, soil texture including sandy).
4. **Circularity & Inflation Assessment:**
   Because positive and negative samples were separated *a priori* by manually partitioned parameter boundaries without overlap, realistic noise, or unobserved confounding, ML models achieved near-perfect scores (AUC > 0.992). Furthermore, because the positive sampling aligned directly with AHP preferred criteria, comparing AHP against ML on this data was fundamentally circular—both models were evaluated against an artificial ground truth hand-crafted to reward their specific assumptions.

**v2 Data Generating Process:**
To address this circularity in Stage 1b:
1. **Candidate-first sampling:** ~3,000 stream candidates are generated across realistic Karnataka sub-watershed terrain and climate distributions before assigning labels.
2. **Contiguous Spatial Blocks:** 8 distinct spatial blocks (`block_id` 1 to 8) are constructed via 2D latitude-longitude geographic grid partitioning (2 latitude × 4 longitude blocks) to ensure rigorous spatial cross-validation.
3. **Latent Process with Unobserved Factors:**
   Labels are assigned via a latent utility function:
   $$z = \sum w_i f_i(\text{observed}) + w_{\text{unobs}} \cdot u + \text{penalties} + \epsilon_{\text{logistic}}$$
   where $u \sim \mathcal{N}(0, 1)$ is an **unobserved factor** (representing unmapped subsurface foundation bedrock depth, localized aquifer fracture porosity, or community administrative approval) and $\epsilon \sim \text{Logistic}(0, 0.65)$ is stochastic disturbance.
4. **Target AUC (0.75 – 0.90):** Because the unobserved factor accounts for substantial variance (~35%) and is omitted from the tabular features provided to models, no model can achieve trivial or circular separation.

**Status:** SYNTHETIC - pipeline test, not a real finding. ASSUMPTION - verify latent factors against local field data in Stage 5.

### D-10: Hard Constraints Filtering Before ML and Scoring

**Options considered:**
- A) Let the ML model and AHP score every raw stream pixel directly, including settlements, steep ravines, and water bodies.
- B) Apply hard engineering and environmental constraints upfront to filter unfeasible sites; sample negatives for ML strictly from the passed sites.

**Choice:** B

**Reason:**
1. ML models are designed to learn complex, non-linear relationships, but having them waste model capacity learning that "you cannot build a check dam in the middle of a reservoir or through an existing village" degrades performance on subtle siting distinctions.
2. If negatives are sampled from unfeasible locations (like steep 45° mountain slopes or wide rivers), an ML model gets artificially high accuracy by learning trivial exclusions rather than true siting suitability. Restricting candidate sites and negative samples to physically plausible stream reaches creates a realistic decision boundary.
3. Every threshold is externalized to `config.yaml` and marked `assumed expert-style judgement; literature support UNVERIFIED (IMSD / Karnataka guidelines to be checked)`:
   - `stream_order`: [1, 3] (check dams are built on lower order streams)
   - `slope_deg`: [1.0, 15.0] (avoids standing ponds or high scour risk)
   - `catchment_area_km2`: >= 1.0 km² (ensures sufficient runoff yield)
   - `valley_width_m`: <= 120.0 m (limits masonry span length and cost)
   - `lulc_class`: exclude `built_up`, `water`, and `forest`
   - `protected_area_flag`: exclude protected areas (statutory conservation law)
   - `dist_to_settlement_m`: >= 150.0 m (safety buffer against backwater inundation)

**Output Files:** `data/tables/candidates_v2.csv` and `outputs/stage1b_constraint_funnel.csv`.
**Status:** SYNTHETIC - pipeline test, not a real finding.

### D-11: AHP Pairwise Comparison Matrix and Principal Eigenvector Scoring

**Options considered:**
- A) Ad-hoc arbitrary weight assignment (e.g. 0.20 slope, 0.20 flow, 0.15 TWI...) without formal consistency checks.
- B) Formal Saaty Analytic Hierarchy Process (AHP) using pairwise comparison matrix, principal eigenvector extraction, and Consistency Ratio (CR) verification.

**Choice:** B

**Reason:**
AHP provides a defensible multi-criteria framework rooted in matrix algebra rather than arbitrary guessing.
1. **Pairwise Judgements Rationale (assumed expert-style judgement; literature support UNVERIFIED):**
   - *Slope and Flow Accumulation (Equal Priority, ~23.5% each):* Slope controls hydraulic scouring and ponding geometry; flow accumulation dictates volume of available runoff. They are given equal top weight and judged 2x more important than TWI/rainfall, 3x more than soil/geology, and 5x more than road distance.
   - *TWI and Rainfall (~14.0% each):* Moisture convergence and precipitation supply.
   - *Soil Texture and Lithology (~8.2% each):* Low-permeability soils and bedrock foundations minimize reservoir seepage and prevent dam breach.
   - *Cropland Fraction Upstream (~5.1%):* Demand indicator for irrigation.
   - *Distance to Road (~3.4%):* Economic/accessibility factor. Secondary to physical viability.
2. **Matrix Consistency Check:**
   Principal eigenvalue $\lambda_{\max} = 8.0961$, Consistency Index $CI = 0.0137$, Saaty Random Index $RI(8) = 1.41$, yielding Consistency Ratio $CR = 0.0097 < 0.10$. The code includes an assertion that aborts execution if $CR \ge 0.10$.
3. **Strict A Priori Independence:**
   AHP weights and fit scoring functions are fixed beforehand and NEVER fitted, tuned, or calibrated using training labels.

**Status:** SYNTHETIC - pipeline test, not a real finding.

### D-12: ML-Only Models with Spatial Block Cross-Validation (Step 3)

**Options considered:**
- A) Standard k-fold random cross-validation.
- B) Leave-one-spatial-block-out cross-validation grouped strictly by `block_id` (8 spatial blocks).

**Choice:** B

**Reason:**
1. Random train-test splits on geospatial data cause severe data leakage because adjacent stream cells share terrain, soil, and precipitation features. The model memorizes regional patterns rather than learning transferable hydrological principles.
2. Under leave-one-block-out CV, each of the 8 geographic zones is held out entirely as an unseen test region. The training fold never sees any pixel from the test block, and categorical encoders are fitted strictly on the training fold.
3. Class imbalance is handled via `class_weight="balanced"` in Random Forest and dynamically calculated `scale_pos_weight` ($n_{\text{neg}} / n_{\text{pos}}$ on the training fold) in XGBoost.
4. Threshold selection: To avoid optimistic test evaluation, the probability classification threshold is selected on the training fold by maximizing the F1 score, then frozen and applied to the held-out test fold.
   - **Important Methodological Note:** Existing F1-tuned-threshold metrics from Step 3 are *tuned on training predictions - NOT used for method comparison*. Full comparative benchmarking across models using standardized thresholding rules is reserved for Step 5.
5. **Synthetic Calibration Note:** Synthetic generator coefficients in `src/generate_synthetic.py` were calibrated to reach a realistic target AUC range (~0.72–0.78), so absolute metric values on synthetic data are **design parameters, not empirical findings**.

**Status:** SYNTHETIC - pipeline test, not a real finding.

---

### D-13: Potential Double-Counting of Distance to Road and Cropland Fraction

**Issue Identified:**
- `dist_to_road_m` is currently used as an input feature for suitability scoring (both AHP and ML models) AND it is used in the multi-objective optimization as the primary driver of `cost_proxy = (valley_width * height) * (1 + 0.0005 * dist_to_road_m)`.
- Similarly, `cropland_fraction_upstream` is used in suitability scoring (higher upstream agriculture = higher irrigation demand = higher suitability) AND downstream agricultural land is penalized in multi-objective optimization as `submerged_cropland_ha`.
- This constitutes a potential **double-counting** of features across the suitability and optimization stages.

**Options Considered:**
- **Option A (Keep both):** Retain them in suitability scoring because historical check dams were preferentially built where roads made construction feasible and near farmland. In optimization, they represent operational cost and environmental trade-offs.
- **Option B (Drop from suitability):** Restrict suitability scoring strictly to biophysical/hydrological criteria (terrain slope, flow accumulation, geology, soil, rainfall, TWI) and reserve socio-economic / logistical factors (`dist_to_road_m`, `cropland_fraction_upstream`) entirely for the post-suitability Pareto optimization stage.

**Choice:** Keep Option A for now to preserve pipeline continuity on synthetic tests, but record this design tension. Decision on whether to drop them will be finalized before running on real data in Stage 6/7.

---

### D-14: Method A — Hybrid Model with ahp_score as an Input Feature (Step 4)

**Options considered:**
- A) Separate AHP and ML models without sharing features, comparing them only at the final ranking stage.
- B) Method A: Feed the prior knowledge distilled in `ahp_score` directly into Random Forest and XGBoost as an additional numeric feature alongside the raw terrain variables.

**Choice:** B

**Reason:**
1. Method A tests whether explicit expert domain knowledge (the compound AHP composite score) provides inductive bias that helps tree-based algorithms identify suitable structures in data-constrained regimes.
2. The exact same 8 spatial blocks and leave-one-block-out isolation rules are maintained. The `ahp_score` is computed without labels beforehand, ensuring that no target leakage occurs.
3. Out-of-fold spatial CV results on synthetic data:
   - RF with AHP: AUC-ROC **0.754 $\pm$ 0.044**, PR-AUC **0.787 $\pm$ 0.072** (vs 0.736 / 0.782 ML-only).
   - XGB with AHP: AUC-ROC **0.720 $\pm$ 0.026**, PR-AUC **0.752 $\pm$ 0.063** (vs 0.721 / 0.766 ML-only).
4. These results provide the foundation for the rigorous standardized 5-method comparison in Step 5.

**Status:** SYNTHETIC - pipeline test, not a real finding.

---

### D-15: Unified Top-$p\%$ Threshold Rule and 5-Method Comparison Benchmark (Step 5)

**Context:**
Comparing AHP scores (continuous [0, 100], rule-based) against ML models (probabilities [0, 1]) requires a fair, uncheatable thresholding rule. Arbitrary fixed thresholds (e.g., 0.5 or 50) fail because the underlying distributions and calibrations differ fundamentally. Per-fold F1-tuning can also introduce noise or bias toward models with sharp local peaks.

**Options Considered:**
1. **Option 1 (Fixed 0.50 cutoff):** Impractical because AHP scores range from 41 to 78, while ML probabilities range from 0.05 to 0.95.
2. **Option 2 (Independently F1-tuned threshold per fold):** Thresholds vary widely between 0.35 and 0.65 across folds, complicating fair comparison between AHP and ML.
3. **Option 3 (Unified Top-$p\%$ Rule):** In each held-out spatial fold, classify the top $p\%$ of candidate sites as positive, where $p$ is the empirical positive rate of the training folds ($p = \text{mean}(y_{\text{train}})$).

**Choice:** Option 3 (Unified Top-$p\%$ Rule).

**Reason:**
1. It simulates the real-world operational planning constraint: an agency has the resources to investigate or construct a fixed quota of high-scoring sites (roughly proportional to the regional prevalence).
2. It completely eliminates threshold leakage and tests pure ranking effectiveness across all methods on equal footing.
3. Paired evaluation demonstrates:
   - RF ML-only $\to$ RF + AHP: Mean $\Delta$AUC is $+0.0175$, with improvement in 6 out of 8 folds.
   - XGB ML-only $\to$ XGB + AHP: Mean $\Delta$AUC is $-0.0017$, with improvement in 2 out of 8 folds.
   - In both cases, fold-to-fold spatial standard deviations (0.044–0.064) exceed the delta, proving that geographical variance between sub-watersheds is more influential than the inclusion of `ahp_score` as a feature.
4. **Notice:** SYNTHETIC - pipeline test, not a real finding. Evaluated on 8 spatial blocks of synthetic v2 data.

---

### D-16: Synthetic Sensitivity Scenarios — AHP-Aligned vs. AHP-Misaligned (Step 5b)

**Context:**
A fundamental critique of expert-weighted systems (like AHP) is that their predictive power depends entirely on whether the engineer's assigned weights match the true hydrologic and geological mechanisms governing check dam viability. If the weights are correct, AHP serves as a helpful prior. If the weights are misspecified, AHP misleads the selection process.

**Implementation:**
Configured `src/generate_synthetic.py` with two label scenarios (preserving the unobserved factor $u \sim \mathcal{N}(0, 1)$ in both):
1. `ahp_aligned`: Ground-truth suitability follows AHP priority ordering (slope and flow accumulation dominate, weights 1.6 and 1.5).
2. `ahp_misaligned`: Ground-truth suitability deliberately departs from AHP (annual rainfall and lithology dominate, weights 2.2 and 1.8; slope and flow have low influence, weights 0.4 and 0.5).

**Benchmark Findings (8 Spatial Folds):**
- **When AHP is aligned:**
  - `AHP-only` achieves **0.720 $\pm$ 0.064** AUC-ROC (pooled 0.716).
  - Feeding `ahp_score` to Random Forest boosts performance from 0.736 to **0.754 $\pm$ 0.044** (improving 6 of 8 folds).
- **When AHP is misaligned:**
  - `AHP-only` AUC-ROC drops to **0.670 $\pm$ 0.055** (pooled 0.663) — a significant loss in ranking quality.
  - In contrast, ML-only models adapt dynamically from training data: `RF ML-only` achieves **0.732 $\pm$ 0.061** (pooled 0.753) and `XGB ML-only` achieves **0.714 $\pm$ 0.061** (pooled 0.734).
  - Adding the misspecified AHP score yields **0.735** for RF, showing tree models learn to suppress unhelpful features.

**Implications for Stage 6 (Real Data):**
In synthetic tests, alignment is controlled programmatically. On real Karnataka field data, the true relationship between terrain features and historical structure longevity is unknown beforehand. The comparison pipeline built here will determine whether civil engineering guidelines or empirical machine learning models better explain real-world check dam outcomes.

**Status:** SYNTHETIC - pipeline test, not a real finding.

---

### D-17: Prevalence Trajectory — Why Positive Rate Changed from 36.6% → 58.8% → 30% (Step 5c)

**Problem Identified:**
After Step 1 the post-constraint positive rate was reported as ~36.6%. By Step 5b it had risen to 58.8%, and both scenarios had different rates (58.8% and 65.4%). This made scenario comparisons unfair (different base rates inflate PR-AUC for the higher-prevalence scenario) and made the top-p% threshold rule unrepresentative of real-world conditions.

**Root Cause Trace (every generator or config change that shifted the rate):**
1. **Step 0 generator recalibration:** After the first ML run showed near-chance AUC (~0.54), the latent signal coefficients were increased substantially (e.g., slope weight raised from ~0.8 to 1.6, fa_suit from ~0.9 to 1.5) to push model performance into the 0.72–0.78 range. This increased signal strength disproportionately for sites that *pass* constraints (which are geologically and hydrologically favorable), causing the post-constraint prevalence to rise from ~36.6% toward ~58.8%.
2. **Hardcoded intercept (-1.8) was not adjusted** after the coefficient change, so the base rate drifted upward.
3. **Misaligned scenario coefficients** (Step 5b) used the same -1.8 intercept but different feature weights, producing a different base rate (65.4%), further breaking cross-scenario fairness.

**Fix (Step 5c):**
Separate calibrated intercepts were binary-searched so that both scenarios produce ~30% post-constraint prevalence:
- `intercept_ahp_aligned = -3.8252` (config key: `synthetic_v2.intercept_ahp_aligned`)
- `intercept_ahp_misaligned = -4.4294` (config key: `synthetic_v2.intercept_ahp_misaligned`)

The target is set by `synthetic_v2.target_positive_rate = 0.30`.
**ASSUMPTION - verify:** In real Karnataka data, existing check dams (positive labels) are expected to be a small fraction of stream candidates. The exact fraction depends on the study area extent and label definition; 30% is a provisional assumption pending real data.

**Signal strength** (feature coefficient magnitudes) was kept identical to Step 3 so that model AUC remains in the 0.70–0.80 design range.

**All earlier Stage 1b metric numbers (Steps 1–5b) are superseded by Step 5c recalibration.** The archive of the pre-calibration outputs is at `outputs/archive_prevalence_v1/`.

**Prevalence summary (all numbers rounded to 4 decimal places):**
| Dataset | n | Positives | Rate |
| :--- | ---: | ---: | :---: |
| Raw v2 (3 000 sites, ahp_aligned) | 3000 | 436 | 0.1453 |
| Post-constraint candidates (ahp_aligned) | 563 | 169 | 0.3002 |
| Post-constraint candidates (ahp_misaligned) | 563 | 168 | 0.2984 |

**Status:** SYNTHETIC - pipeline test, not a real finding.

---

### D-18: Agreement Map — Why ML-Only Scores Are Used, and Why RF Is the Default (Step 6)

**Context:**
The agreement map cross-ranks sites by `ahp_score` (rule-based, computed without labels) and an ML out-of-fold probability. To keep these two scores **independent**, the ML score used here must come from a model that did **not** receive `ahp_score` as a feature. Using Method A (RF + ahp_score) would create circular dependency: a site highly ranked by AHP would also receive a higher ML probability partly because AHP was an input, so the two scores would no longer reflect separate lines of evidence.

**Choice of ML source:**
Default is `rf_ml_only` (RF ML-only out-of-fold probability). Config key: `agreement.ml_source`.

**Why RF rather than XGBoost?**
In the Step 5c benchmark, fold-mean AUC-ROC for RF ML-only and XGB ML-only differ by less than the fold-to-fold standard deviation across 8 blocks. This difference does **not** qualify as a performance finding. The choice of RF as default is therefore a convention (Random Forest is slightly more stable across small-sample folds) rather than a performance claim. Users who prefer XGBoost may change `agreement.ml_source` to `xgb_ml_only` without affecting the pipeline logic.

**Fixed AHP/ML Blend Removed:**
No fixed 70/30 or similar blend was found in the codebase. The `agreement:` block in `config.yaml` previously contained only class label strings. The agreement map uses a threshold-based classification (top X% separately for each score) rather than any weighted average. This design choice is intentional: a threshold-based crossing of two independent lines of evidence is more robust and interpretable than a fixed linear blend whose weights would need to be justified separately.

**Status:** SYNTHETIC - pipeline test, not a real finding.

---

### D-19: Keeping `dist_to_road_m` and `cropland_fraction_upstream` in Both Suitability and Objectives (Step 6b)

**Context:**
As first noted in D-13, `dist_to_road_m` and `cropland_fraction_upstream` appear in both the suitability scoring stage (AHP and ML features) and the Step 7 optimization objectives (`cost_proxy` and `submerged_cropland_ha`).

**Decision:**
Keep both features in both stages for pipeline continuity, and explicitly **document this as a limitation**: sites close to roads or with high upstream cropland can be rewarded during suitability filtering and again penalized or rewarded during multi-objective trade-off ranking.

**Status:** Documented limitation (applies to both synthetic and real-data stages unless explicitly separated later).

---

### D-20: Step 7 Optimization Ranking & SCS Curve Number Runoff Cap (`src/hydrology.py`)

**Context:**
`src/hydrology.py` was previously a 4-line placeholder stub with no SCS Curve Number function. To enforce realistic hydrological runoff caps in Step 7 without inventing unverified field parameters, we implemented `compute_scs_cn()` and `compute_runoff_volume_m3()` in `src/hydrology.py` with all parameters in `config.yaml` (`hydrology:` block) marked `ASSUMPTION - verify`.

**Ranking Design:**
- Sites from `both_high` (104 sites; fallback to `ml_only_high` + `ahp_only_high` if < 15 sites) are evaluated across a 6-height grid (`[1.5, 2.0, 2.5, 3.0, 3.5, 4.0]` m, ASSUMPTION - verify), yielding 624 `(site, height)` variants.
- Each variant is ranked both by 3 min-max weighted presets (`balanced`, `water_first`, `low_cost`) and by exact Pareto non-dominated sorting (`pymoo.util.nds.non_dominated_sorting.NonDominatedSorting`).
- Site-level selection keeps the lowest Pareto front per site, breaking ties by `score_balanced`.

**Status:** SYNTHETIC - pipeline test, not a real finding.

---

### D-21: Step 7b — Brute-Force Exact Pareto Sorting vs. NSGA-II

**Context:**
In Step 7, the decision space has only 104 sites × 6 discrete dam heights = 624 variants. In Step 7b, we ran `pymoo` NSGA-II over the same discrete `(site_index, height_index)` space and compared its recovered front against the exact brute-force Front 1.

**Decision:**
Use exact brute-force non-dominated sorting (`NonDominatedSorting`) for the current discrete problem. **For a few hundred variants, brute-force is exact and NSGA-II adds nothing except validating the method.** NSGA-II would matter if the decision space were continuous (e.g., continuous dam height or reservoir geometry) or much larger (e.g., selecting a joint portfolio of $k$ sites simultaneously out of hundreds of candidates).

**Status:** SYNTHETIC - pipeline test, not a real finding.

---

### D-22: Step 7c — Ranking Robustness, NSGA-II Evaluation Budget, Height Clustering, and Storage Assumptions

1. **Ranking Robustness (Balanced vs. Preset Sensitivity):**
   At site level, the top-10 overlap between `balanced` and `low_cost` is **0**, and between `balanced` and `water_first` is **6**. Because a single weighted ranking is sensitive to subjective preset weights, it is **not robust**. The recommended output is therefore the **Pareto Front 1** combined with **robust sites** (`pareto_front == 1` and in the top 10 for at least 2 of the 3 presets, saved to `outputs/stage1b_robust_sites.csv`).

2. **NSGA-II Population Cap & Evaluation Count:**
   In Step 7b, NSGA-II recovery at `pop_size = 50` was capped at `<= 50/99` (`47/99` and `46/99`) simply because the exact Pareto front has 99 variants and the population can hold at most 50 individuals — this is a population-size cap, not an algorithm failure. Also note that `pop 100 × 40 generations` performs ~4,000 objective evaluations compared to only 624 variants for exact brute-force sorting.

3. **Height Clustering at Grid Extremes (`best_height_m` Limitation):**
   In `outputs/stage1b_best_height_histogram.png`, selected `best_height_m` values cluster at the grid extremes (`1.5 m` and `4.0 m`) because all three objectives are monotonic in dam height `h` (`effective_storage_m3` increases with `h` up to the runoff cap, while `cost_proxy` and `submerged_ha` both increase with `h`). Documented as a limitation of the simplified geometric model.

4. **Arbitrary Storage Assumptions (Real-Data Requirement):**
   Synthetic storage values are driven by arbitrary assumed parameters (`storage_efficiency_factor = 0.60`, `storm_event_fraction = 0.15`, `capture_fraction = 0.25`). Real-data stages must replace this simplified wedge formula with a **DEM-based reservoir volume** calculation (stage–storage curve from the 30 m DEM).

**Status:** SYNTHETIC - pipeline test, not a real finding.

---

### Stage 1b Closing Summary (D-09 through D-22)

- **D-09–D-10:** Synthetic v2 schema (8 spatial blocks) and 7 hard constraint rules applied *before* ML/AHP.
- **D-11–D-14:** Eigenvector AHP (`CR = 0.0097 < 0.10`, no labels), spatial block CV for RF/XGBoost, documented double-counting limitation (`dist_to_road_m`, `cropland_fraction_upstream`), and Method A (`ahp_score` as ML feature).
- **D-15–D-17:** Unified top-`p%` comparison benchmark, `ahp_aligned` vs `ahp_misaligned` sensitivity scenarios, and prevalence calibration (`target_positive_rate = 0.30`).
- **D-18–D-19:** Agreement map uses independent ML-only (`rf_ml_only` by convention, `< fold std` difference from XGB); road/cropland overlap kept and documented as a limitation.
- **D-20–D-22:** SCS-CN runoff cap in `src/hydrology.py`, brute-force exact Pareto sorting vs NSGA-II validation, preset-sensitivity (`balanced` vs `low_cost` overlap = 1 using preset-best variants, 0 on `balanced` variants), extreme-height clustering limitation, and DEM-based volume requirement for real data.

---

## Stage 2 Decisions

### D-23: Stage 2 Real-Data Setup & Strict No-Guessing Guard (`src/real/setup_check.py`)

- Added `real:` section in `config.yaml` for the Bhairasagara watershed (`Chikkaballapur District, Karnataka`) with `crs: EPSG:32643` (**ASSUMPTION - verify**), `aoi_buffer_m: 1000`, `stream_threshold_km2: 0.5` (**ASSUMPTION - verify**), `candidate_spacing_m: 100`, and `pour_point_lon/lat: null`.
- All real-data files are isolated under `data/real/`, `outputs/real/`, and `docs/data/real/` so synthetic Stage 1b outputs are never overwritten.
- `data/real/raw/` and `data/real/processed/` are gitignored; `data/real/tables/` remains tracked.
- Added `validate_real_aoi_or_pour_point()` so the pipeline stops loudly whenever neither `data/real/raw/manual/aoi.geojson` nor `(pour_point_lon, pour_point_lat)` is provided — preventing any guessed coordinates.

---

### D-24: Stage 2 Step 2 — Open-Data Downloads & CHIRPS Manual Fallback (`src/real/download_data.py`)

- Set `real.pour_point_lon = 77.719462` and `real.pour_point_lat = 13.666319` in `config.yaml` (30 km × 30 km buffered download box around the pour point).
- Downloaded and reprojected to `EPSG:32643`:
  - Copernicus GLO-30 DEM (`N13_00_E077_00`, 30 m)
  - ESA WorldCover 2021 v200 (`N12E075`, 10 m, nearest-neighbor resampling)
  - OpenStreetMap roads (1,681 features) and settlements (284 features) via Overpass API
- CHIRPS v2.0 annual `.tif` returned `HTTP 404`; per project integrity rules, did not fabricate rainfall and created `data/real/raw/manual/rainfall_mean_mm.txt` as a manual placeholder.
- Soil and lithology are not downloaded automatically and are documented in `DATA_SOURCES.md`.

---

*(continue for each stage)*
