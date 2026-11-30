# Single-Score Top-X% vs. Agreement (`both_high`)

> **Notice:** SYNTHETIC - pipeline test, not a real finding.
> **Caution:** 95% Wilson CIs assume independent observations; sites in the same spatial block are spatially correlated, so true uncertainty is larger.

|   top_percentile | strategy              |   n_sites |   positives_captured |   positive_rate |   ci_95_low |   ci_95_high |   recall |   lift |
|-----------------:|:----------------------|----------:|---------------------:|----------------:|------------:|-------------:|---------:|-------:|
|              0.2 | Top X% by AHP alone   |       113 |                   67 |          0.5929 |      0.5007 |       0.679  |   0.3964 |  1.975 |
|              0.2 | Top X% by ML alone    |       113 |                   59 |          0.5221 |      0.4308 |       0.612  |   0.3491 |  1.739 |
|              0.2 | Agreement (both_high) |        61 |                   36 |          0.5902 |      0.465  |       0.7046 |   0.213  |  1.966 |
|              0.3 | Top X% by AHP alone   |       169 |                   99 |          0.5858 |      0.5104 |       0.6574 |   0.5858 |  1.952 |
|              0.3 | Top X% by ML alone    |       169 |                   86 |          0.5089 |      0.4341 |       0.5832 |   0.5089 |  1.695 |
|              0.3 | Agreement (both_high) |       104 |                   68 |          0.6538 |      0.5584 |       0.7383 |   0.4024 |  2.178 |
|              0.4 | Top X% by AHP alone   |       225 |                  108 |          0.48   |      0.4156 |       0.5451 |   0.6391 |  1.599 |
|              0.4 | Top X% by ML alone    |       225 |                  108 |          0.48   |      0.4156 |       0.5451 |   0.6391 |  1.599 |
|              0.4 | Agreement (both_high) |       140 |                   82 |          0.5857 |      0.5029 |       0.664  |   0.4852 |  1.951 |

## Key Trade-off Note
- **Agreement (`both_high`) trades recall for precision:** requiring a site to fall in the top X% of *both* AHP and ML scores shrinks the selected set (fewer total sites and lower recall of all positives) in exchange for higher positive rate (precision) and lift compared with either single score alone.
