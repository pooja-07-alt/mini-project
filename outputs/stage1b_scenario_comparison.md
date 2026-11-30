# Stage 1b Scenario Comparison: AHP-Aligned vs. AHP-Misaligned

> **Notice:** SYNTHETIC - pipeline test, not a real finding.
> Tests sensitivity of hybrid and ML-only approaches to misspecified expert weights.
> Exact post-constraint prevalence: `ahp_aligned` = 169/563 (0.3002), `ahp_misaligned` = 168/563 (0.2984).
> Comparisons use **fold-mean AUC-ROC only**. Pooled values are shown in the table but
> are NOT used in the narrative below, to avoid mixing evaluation scopes.

| Scenario       | Method          | AUC-ROC (mean ± std)   | PR-AUC (mean ± std)   |   Pooled AUC-ROC |   Pooled PR-AUC |
|:---------------|:----------------|:-----------------------|:----------------------|-----------------:|----------------:|
| ahp_aligned    | AHP-only        | 0.753 ± 0.085          | 0.594 ± 0.103         |            0.741 |           0.569 |
| ahp_aligned    | RF ML-only      | 0.734 ± 0.059          | 0.537 ± 0.096         |            0.743 |           0.525 |
| ahp_aligned    | XGB ML-only     | 0.743 ± 0.058          | 0.547 ± 0.098         |            0.743 |           0.521 |
| ahp_aligned    | RF + ahp_score  | 0.765 ± 0.065          | 0.596 ± 0.085         |            0.767 |           0.577 |
| ahp_aligned    | XGB + ahp_score | 0.741 ± 0.058          | 0.552 ± 0.092         |            0.741 |           0.521 |
| ahp_misaligned | AHP-only        | 0.678 ± 0.101          | 0.500 ± 0.077         |            0.657 |           0.452 |
| ahp_misaligned | RF ML-only      | 0.767 ± 0.082          | 0.592 ± 0.108         |            0.783 |           0.583 |
| ahp_misaligned | XGB ML-only     | 0.767 ± 0.066          | 0.600 ± 0.105         |            0.782 |           0.602 |
| ahp_misaligned | RF + ahp_score  | 0.775 ± 0.082          | 0.606 ± 0.107         |            0.785 |           0.58  |
| ahp_misaligned | XGB + ahp_score | 0.767 ± 0.058          | 0.604 ± 0.105         |            0.781 |           0.597 |

## Scenario Comparison (fold-mean AUC-ROC)

### AHP-only across scenarios
- `ahp_aligned`:    fold-mean AUC = 0.753 ± 0.085
- `ahp_misaligned`: fold-mean AUC = 0.678 ± 0.101
- Scenario drop: +0.075  (fold std range: 0.085–0.101)
- **Assessment:** The drop (+0.075) is SMALLER than the fold-to-fold std (0.085–0.101) — this pattern is **suggestive, not established**, and we do NOT call the aligned scenario meaningfully better than misaligned on this basis.

### RF ML-only and XGB ML-only across scenarios
- `RF ML-only`:  `ahp_aligned` = 0.734 ± 0.059 vs `ahp_misaligned` = 0.767 ± 0.082 (diff = +0.033; fold std range: 0.059–0.082)
- `XGB ML-only`: `ahp_aligned` = 0.743 ± 0.058 vs `ahp_misaligned` = 0.767 ± 0.066 (diff = +0.024; fold std range: 0.058–0.066)
- **Assessment:** For RF ML-only, the difference (+0.033) is SMALLER than the fold-to-fold std — suggestive, not established. For XGB ML-only, the difference (+0.024) is SMALLER than the fold-to-fold std — suggestive, not established.

## Paired Per-Fold Gap (AHP-only minus ML-only)
- Saved per-fold table: `outputs/stage1b_scenario_paired_gap.csv`
- `ahp_aligned`:    mean(AHP - RF) = +0.0184 (AHP > RF in 4/8 folds); mean(AHP - XGB) = +0.0102 (AHP > XGB in 5/8 folds).
- `ahp_misaligned`: mean(AHP - RF) = -0.0895 (AHP > RF in 1/8 folds); mean(AHP - XGB) = -0.0892 (AHP > XGB in 1/8 folds).
- **Careful interpretation:** In `ahp_aligned`, AHP-only and ML-only sit within fold-to-fold noise of each other, whereas in `ahp_misaligned`, AHP-only trails both ML-only models on average across folds, though fold-level gaps still vary across the 8 spatial blocks so the contrast remains suggestive rather than conclusive on synthetic data.

## Why This Matters
- **8 synthetic folds on 563 sites.** These numbers test pipeline mechanics, not real-world findings.
- **Both scenarios are calibrated near 30% prevalence** so AUC-ROC and PR-AUC comparisons between scenarios are fair.
- **In real data:** Whether expert AHP weights align with ground truth is unknown *a priori*.
  Running this code on real Karnataka spatial data (Stage 6) will give the empirical answer.
- **No method is called 'better'** unless the fold-mean delta exceeds the fold-to-fold std.

## Methodological Disclaimer
- Synthetic data with calibrated label-generation intercepts (design parameters, not findings).
- Scenario comparison uses fold-mean AUC-ROC only (8 folds). Never mix fold-mean and pooled.
- **No real-world civil engineering conclusions should be drawn from these numbers.**