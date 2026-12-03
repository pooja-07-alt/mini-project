# Stage 1b Method Comparison Table

> **Note:** Evaluated across 8 leave-one-block-out spatial folds using a standardized threshold rule:
> in each fold, the top p% of sites by score are flagged, where p is the positive prevalence of the training folds.
> **Notice:** SYNTHETIC - pipeline test, not a real finding.

| Method          | AUC-ROC (mean ± std)   | PR-AUC (mean ± std)   | Precision@top-10% (mean ± std)   | Recall@top-10% (mean ± std)   | Precision@top-20% (mean ± std)   | Recall@top-20% (mean ± std)   | F1 top-p% (mean ± std)   |   Pooled AUC-ROC |   Pooled PR-AUC |
|:----------------|:-----------------------|:----------------------|:---------------------------------|:------------------------------|:---------------------------------|:------------------------------|:-------------------------|-----------------:|----------------:|
| AHP-only        | 0.753 ± 0.085          | 0.594 ± 0.103         | 0.629 ± 0.162                    | 0.217 ± 0.062                 | 0.602 ± 0.102                    | 0.420 ± 0.124                 | 0.531 ± 0.075            |            0.741 |           0.569 |
| RF ML-only      | 0.734 ± 0.059          | 0.537 ± 0.096         | 0.562 ± 0.179                    | 0.193 ± 0.073                 | 0.504 ± 0.076                    | 0.348 ± 0.072                 | 0.495 ± 0.044            |            0.743 |           0.525 |
| XGB ML-only     | 0.743 ± 0.058          | 0.547 ± 0.098         | 0.541 ± 0.139                    | 0.186 ± 0.058                 | 0.546 ± 0.085                    | 0.377 ± 0.082                 | 0.520 ± 0.073            |            0.743 |           0.521 |
| RF + ahp_score  | 0.765 ± 0.065          | 0.596 ± 0.085         | 0.647 ± 0.115                    | 0.227 ± 0.076                 | 0.572 ± 0.095                    | 0.400 ± 0.129                 | 0.566 ± 0.074            |            0.767 |           0.577 |
| XGB + ahp_score | 0.741 ± 0.057          | 0.552 ± 0.092         | 0.532 ± 0.150                    | 0.184 ± 0.069                 | 0.565 ± 0.107                    | 0.392 ± 0.112                 | 0.495 ± 0.067            |            0.741 |           0.521 |

### Paired Comparison (ML-Only vs ML + ahp_score):

- **Random Forest:** Mean $\Delta$AUC = `+0.0303`, improved in `7 / 8` folds.
- **XGBoost:** Mean $\Delta$AUC = `-0.0018`, improved in `5 / 8` folds.
