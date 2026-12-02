# Equal-Size Comparison: Top-n Single/Rank-Average vs. Agreement (`both_high`)

> **Notice:** SYNTHETIC - pipeline test, not a real finding.
> **Uncertainty caution:** 95% Wilson confidence intervals ignore spatial correlation between sites in the same block, so true uncertainty is larger.

|   target_n |   top_percentile | strategy                                |   n_sites |   positives |   precision | 95% Wilson CI    |   recall |   lift |
|-----------:|-----------------:|:----------------------------------------|----------:|------------:|------------:|:-----------------|---------:|-------:|
|         61 |              0.2 | Top-n by AHP alone                      |        61 |          40 |      0.6557 | [0.5305, 0.7625] |   0.2367 |  2.184 |
|         61 |              0.2 | Top-n by ML alone                       |        61 |          36 |      0.5902 | [0.4650, 0.7046] |   0.213  |  1.966 |
|         61 |              0.2 | Top-n by avg percentile rank (AHP + ML) |        61 |          37 |      0.6066 | [0.4812, 0.7193] |   0.2189 |  2.021 |
|         61 |              0.2 | Agreement (both_high at top-20%)        |        61 |          36 |      0.5902 | [0.4650, 0.7046] |   0.213  |  1.966 |
|        104 |              0.3 | Top-n by AHP alone                      |       104 |          62 |      0.5962 | [0.5001, 0.6854] |   0.3669 |  1.986 |
|        104 |              0.3 | Top-n by ML alone                       |       104 |          54 |      0.5192 | [0.4242, 0.6128] |   0.3195 |  1.73  |
|        104 |              0.3 | Top-n by avg percentile rank (AHP + ML) |       104 |          66 |      0.6346 | [0.5388, 0.7208] |   0.3905 |  2.114 |
|        104 |              0.3 | Agreement (both_high at top-30%)        |       104 |          68 |      0.6538 | [0.5584, 0.7383] |   0.4024 |  2.178 |
|        140 |              0.4 | Top-n by AHP alone                      |       140 |          81 |      0.5786 | [0.4957, 0.6572] |   0.4793 |  1.927 |
|        140 |              0.4 | Top-n by ML alone                       |       140 |          78 |      0.5571 | [0.4744, 0.6368] |   0.4615 |  1.856 |
|        140 |              0.4 | Top-n by avg percentile rank (AHP + ML) |       140 |          84 |      0.6    | [0.5172, 0.6774] |   0.497  |  1.999 |
|        140 |              0.4 | Agreement (both_high at top-40%)        |       140 |          82 |      0.5857 | [0.5029, 0.6640] |   0.4852 |  1.951 |

## Careful Interpretation
- **n = 61:** `both_high` (0.590 [0.465, 0.705]) overlaps in 95% Wilson CI with all three equal-size baselines (highest baseline: Top-n by AHP alone at 0.656 [0.530, 0.762]).
- **n = 104:** `both_high` (0.654 [0.558, 0.738]) overlaps in 95% Wilson CI with all three equal-size baselines (highest baseline: Top-n by avg percentile rank (AHP + ML) at 0.635 [0.539, 0.721]).
- **n = 140:** `both_high` (0.586 [0.503, 0.664]) overlaps in 95% Wilson CI with all three equal-size baselines (highest baseline: Top-n by avg percentile rank (AHP + ML) at 0.600 [0.517, 0.677]).
- Because the 95% Wilson intervals for `both_high` overlap with the equal-size single-score and percentile-average baselines at every tested `n` (and true spatial-block uncertainty is even wider), **this equal-size comparison does NOT establish that `both_high` outperforms single-score or rank-average selection at the same sample size**.
- The practical role of `both_high` is therefore **interpretability and multi-evidence consensus** (requiring both domain rules and empirical ML to agree), rather than a proven precision advantage over top-n ranking.
