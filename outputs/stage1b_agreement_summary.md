# Stage 1b Step 6: AHP/ML Agreement Map Summary

> **SYNTHETIC - pipeline test, not a real finding.**
> Computed on synthetic v2 data (563 candidates, 169/563 = 0.3002 prevalence).
> **Uncertainty caution:** 95% Wilson confidence intervals treat sites as independent; because sites within the same spatial block are spatially correlated, the true uncertainty is larger.

## Configuration
- `agreement.top_percentile = 0.30` (top 30% by each score = "high")
- `agreement.ml_source = rf_ml_only` (RF ML-only OOF probability; independent of ahp_score)

## Agreement Statistics (top 30%)

| Metric | Value |
|:---|:---:|
| Overall positive rate | 0.3002 |
| Spearman ρ(ahp_score, ml_score) | 0.5123 (p = 0.0000) |
| Cohen's kappa (top-30% by AHP vs ML) | 0.4504 |

## Per-Class Statistics (top 30%)

| Class         |   Count |   Share |   Positive Rate | 95% Wilson CI   |   Lift |
|:--------------|--------:|--------:|----------------:|:----------------|-------:|
| both_high     |     104 |   0.185 |           0.654 | [0.558, 0.738]  |   2.18 |
| ml_only_high  |      65 |   0.116 |           0.277 | [0.183, 0.396]  |   0.92 |
| ahp_only_high |      65 |   0.116 |           0.477 | [0.360, 0.596]  |   1.59 |
| both_low      |     329 |   0.584 |           0.158 | [0.123, 0.201]  |   0.53 |

**Description (SYNTHETIC):**
- `both_high`: sites in the top 30% of both AHP and ML scores (pos_rate = 0.654, 95% Wilson CI [0.558, 0.738], lift = 2.18).
- `ahp_only_high`: sites in the top 30% of AHP score only, not ML score (pos_rate = 0.477, 95% Wilson CI [0.360, 0.596], lift = 1.59).
- `ml_only_high`: sites in the top 30% of ML score only, not AHP score (pos_rate = 0.277, 95% Wilson CI [0.183, 0.396], lift = 0.92).
- `both_low`: sites below the top 30% on both scores (pos_rate = 0.158, 95% Wilson CI [0.123, 0.201], lift = 0.53).
- Note: **Agreement (`both_high`) trades recall for precision** (see `outputs/stage1b_single_vs_agreement.md`).

## Sensitivity Table (X = 20%, 30%, 40%)

|   top_percentile | class         |   count |   share |   pos_rate | 95% Wilson CI   |   lift |   spearman_rho |   kappa |
|-----------------:|:--------------|--------:|--------:|-----------:|:----------------|-------:|---------------:|--------:|
|              0.2 | both_high     |      61 |  0.1083 |     0.5902 | [0.465, 0.705]  |  1.966 |         0.5123 |  0.4243 |
|              0.2 | ml_only_high  |      52 |  0.0924 |     0.4423 | [0.316, 0.577]  |  1.473 |         0.5123 |  0.4243 |
|              0.2 | ahp_only_high |      52 |  0.0924 |     0.5962 | [0.461, 0.718]  |  1.986 |         0.5123 |  0.4243 |
|              0.2 | both_low      |     398 |  0.7069 |     0.1985 | [0.162, 0.240]  |  0.661 |         0.5123 |  0.4243 |
|              0.3 | both_high     |     104 |  0.1847 |     0.6538 | [0.558, 0.738]  |  2.178 |         0.5123 |  0.4504 |
|              0.3 | ml_only_high  |      65 |  0.1155 |     0.2769 | [0.183, 0.396]  |  0.923 |         0.5123 |  0.4504 |
|              0.3 | ahp_only_high |      65 |  0.1155 |     0.4769 | [0.360, 0.596]  |  1.589 |         0.5123 |  0.4504 |
|              0.3 | both_low      |     329 |  0.5844 |     0.1581 | [0.123, 0.201]  |  0.527 |         0.5123 |  0.4504 |
|              0.4 | both_high     |     140 |  0.2487 |     0.5857 | [0.503, 0.664]  |  1.951 |         0.5123 |  0.3707 |
|              0.4 | ml_only_high  |      85 |  0.151  |     0.3059 | [0.218, 0.410]  |  1.019 |         0.5123 |  0.3707 |
|              0.4 | ahp_only_high |      85 |  0.151  |     0.3059 | [0.218, 0.410]  |  1.019 |         0.5123 |  0.3707 |
|              0.4 | both_low      |     253 |  0.4494 |     0.1383 | [0.101, 0.186]  |  0.461 |         0.5123 |  0.3707 |

## Outputs
- `outputs/stage1b_agreement_sites.csv` — all sites with agreement_class
- `outputs/field_verification.csv` — disagreement sites (ml_only_high + ahp_only_high) with reason
- `outputs/stage1b_single_vs_agreement.csv` & `.md` — single-score vs agreement precision/recall trade-off
- `docs/data/agreement_sites.geojson` — GeoJSON FeatureCollection [lon, lat] order
- `outputs/stage1b_agreement_map.png` — scatter plot coloured by class
- `outputs/stage1b_agreement_sensitivity.csv` — sensitivity for X=20%, 30%, 40% with 95% Wilson CIs

Decision D-18 in `DECISIONS.md`.
