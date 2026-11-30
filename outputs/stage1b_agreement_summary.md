# Stage 1b Step 6: AHP/ML Agreement Map Summary

> **SYNTHETIC - pipeline test, not a real finding.**
> Computed on synthetic v2 data (563 candidates, 30% prevalence).

## Configuration
- `agreement.top_percentile = 0.30` (top 30% by each score = "high")
- `agreement.ml_source = rf_ml_only` (RF ML-only OOF probability; independent of ahp_score)

## Agreement Statistics (top 30%)

| Metric | Value |
|:---|:---:|
| Overall positive rate | 0.3002 |
| Spearman ρ(ahp_score, ml_score) | 0.5123 (p < 0.0001) |
| Cohen's kappa (top-30% by AHP vs top-30% by ML) | 0.4504 |

## Per-Class Statistics (top 30%)

| Class | Count | Share | Positive Rate | Lift |
|:---|:---:|:---:|:---:|:---:|
| both_high | 104 | 0.185 | 0.654 | 2.18 |
| ml_only_high | 65 | 0.116 | 0.277 | 0.92 |
| ahp_only_high | 65 | 0.116 | 0.477 | 1.59 |
| both_low | 329 | 0.584 | 0.158 | 0.53 |

**Interpretation (SYNTHETIC):**
- `both_high` sites have a positive rate of 65.4% and lift of 2.18 — these would be the first priority for field visits.
- `ahp_only_high` sites (AHP recommends, ML does not) have a 47.7% positive rate — still above baseline, worth secondary investigation.
- `ml_only_high` sites (ML recommends, AHP does not) have a 27.7% positive rate — slightly below the overall 30% base rate; expert rules may be filtering out some sites that happen to have positive labels (possibly due to synthetic data properties, not a real finding).
- `both_low` sites have a 15.8% positive rate (lift 0.53) — correctly deprioritized by both methods.

The moderate Spearman ρ = 0.51 means the two signals rank sites similarly but not identically — agreement map classification is meaningful.

## Sensitivity Table (X = 20%, 30%, 40%)

| X% | Class | Count | Share | Pos. Rate | Lift | Spearman ρ | Kappa |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| 20% | both_high | 61 | 0.108 | 0.590 | 1.97 | 0.512 | 0.424 |
| 20% | ml_only_high | 52 | 0.092 | 0.442 | 1.47 | 0.512 | 0.424 |
| 20% | ahp_only_high | 52 | 0.092 | 0.596 | 1.99 | 0.512 | 0.424 |
| 20% | both_low | 398 | 0.707 | 0.199 | 0.66 | 0.512 | 0.424 |
| 30% | both_high | 104 | 0.185 | 0.654 | 2.18 | 0.512 | 0.450 |
| 30% | ml_only_high | 65 | 0.116 | 0.277 | 0.92 | 0.512 | 0.450 |
| 30% | ahp_only_high | 65 | 0.116 | 0.477 | 1.59 | 0.512 | 0.450 |
| 30% | both_low | 329 | 0.584 | 0.158 | 0.53 | 0.512 | 0.450 |
| 40% | both_high | 140 | 0.249 | 0.586 | 1.95 | 0.512 | 0.371 |
| 40% | ml_only_high | 85 | 0.151 | 0.306 | 1.02 | 0.512 | 0.371 |
| 40% | ahp_only_high | 85 | 0.151 | 0.306 | 1.02 | 0.512 | 0.371 |
| 40% | both_low | 253 | 0.449 | 0.138 | 0.46 | 0.512 | 0.371 |

## Outputs
- `outputs/stage1b_agreement_sites.csv` — all 563 sites with agreement_class
- `outputs/field_verification.csv` — 130 disagreement sites (ml_only_high + ahp_only_high) with reason
- `docs/data/agreement_sites.geojson` — GeoJSON FeatureCollection [lon, lat] order
- `outputs/stage1b_agreement_map.png` — scatter plot coloured by class
- `outputs/stage1b_agreement_sensitivity.csv` — sensitivity for X=20%, 30%, 40%

Decision D-18 in `DECISIONS.md`.
