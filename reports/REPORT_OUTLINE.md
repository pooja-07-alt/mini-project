# Final Project Report Outline

> Use this outline to assemble the final academic/engineering report. Every section lists the exact pipeline output file or figure that feeds it.

1. **Title & Abstract**
   - Summarize hybrid AHP + ML + Pareto optimization pipeline, study area (Karnataka sub-watershed), and key findings (clearly distinguishing Stage 1b synthetic validation from Stages 2–7 real-data results).
2. **Introduction & Problem Statement**
   - Sources: `README.md`, `DECISIONS.md` (D-01 to D-07).
3. **Study Area & Data Sources**
   - Sources: `DATA_SOURCES.md`, `docs/CITATIONS_TO_VERIFY.md`.
4. **Methodology**
   - **Hard Constraints Filtering:** `src/constraints.py`, `outputs/stage1b_constraint_funnel.csv`, `DECISIONS.md` (D-10).
   - **AHP Suitability Scoring:** `src/ahp.py`, `config.yaml` (`ahp:` block), `DECISIONS.md` (D-11).
   - **ML Models & Spatial Block CV:** `src/ml_model.py`, `outputs/stage1b_block_class_counts.csv`, `DECISIONS.md` (D-12, D-14).
   - **AHP / ML Agreement Map:** `src/agreement.py`, `DECISIONS.md` (D-18).
   - **Multi-Objective Optimization & SCS-CN Runoff Cap:** `src/hydrology.py`, `src/optimization.py`, `ARCHITECTURE.md` (Step 7 formulas), `DECISIONS.md` (D-20, D-21, D-22).
5. **Results (Pipeline Validation / Real Data)**
   - **5-Method Benchmark:** `outputs/stage1b_comparison_table.csv`, `outputs/stage1b_per_fold_metrics.csv`, `outputs/stage1b_roc_pr_curves.png`, `outputs/stage1b_comparison_notes.md`.
   - **Feature Importance & Interpretability:** `outputs/stage1b_shap_summary.png`.
   - **Scenario Sensitivity (`ahp_aligned` vs `ahp_misaligned`):** `outputs/stage1b_scenario_comparison.csv`, `outputs/stage1b_scenario_paired_gap.csv`, `outputs/stage1b_scenario_notes.md`.
   - **Agreement Map & Equal-Size Comparison:** `outputs/stage1b_agreement_map.png`, `outputs/stage1b_agreement_sensitivity.csv`, `outputs/stage1b_single_vs_agreement.csv`, `outputs/stage1b_equal_size_comparison.csv`, `outputs/field_verification.csv`.
   - **Optimization Ranking & Robustness:** `outputs/stage1b_top15_ranked_sites.csv`, `outputs/stage1b_robust_sites.csv`, `outputs/stage1b_rank_sensitivity.csv`, `outputs/stage1b_optimization_tradeoffs.png`, `outputs/stage1b_best_height_histogram.png`, `outputs/stage1b_nsga2_validation.csv`.
6. **Interactive Web Dashboard**
   - Sources: `docs/index.html`, `src/dashboard_export.py`, `docs/data/summary.json`.
7. **Limitations & Future Work**
   - Sources: `docs/LIMITATIONS.md`, `docs/REAL_DATA_CHECKLIST.md`, `DECISIONS.md` (D-13, D-19, D-22).
8. **Appendix: Unverified Citations & Reproducibility**
   - Sources: `docs/CITATIONS_TO_VERIFY.md`, `src/run_pipeline.py`, `requirements.txt`.
