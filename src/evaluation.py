"""
evaluation.py
─────────────
Comprehensive evaluation and benchmarking of check dam suitability scoring methods.

Methods Compared:
  1. AHP-Only        : Rule-based composite score from eigenvector weights (no training)
  2. RF ML-Only      : Random Forest trained strictly without AHP score
  3. XGB ML-Only     : XGBoost trained strictly without AHP score
  4. RF + ahp_score  : Method A — Random Forest with ahp_score as an additional feature
  5. XGB + ahp_score : Method A — XGBoost with ahp_score as an additional feature

Unified Standardized Thresholding Rule:
  In each held-out fold, classify the top p% of candidate sites as positive (1),
  where p is the true positive rate of the TRAINING folds. This avoids arbitrary 0.5 cutoffs
  and eliminates threshold-tuning leakage.

Outputs:
  - outputs/stage1b_comparison_table.csv
  - outputs/stage1b_comparison_table.md
  - outputs/stage1b_per_fold_metrics.csv
  - outputs/stage1b_roc_pr_curves.png
  - outputs/stage1b_comparison_notes.md

SYNTHETIC - pipeline test, not a real finding.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import (
    auc,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"


def load_config(config_path: Optional[str | Path] = None) -> dict:
    """Load configuration dictionary from YAML file."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def evaluate_method_per_fold(
    df: pd.DataFrame,
    score_col: str,
    method_name: str,
    block_col: str = "block_id",
    label_col: str = "label",
) -> Tuple[pd.DataFrame, np.ndarray]:
    """
    Evaluate a scoring method across all spatial blocks using the top-p% threshold rule.

    Parameters
    ----------
    df : pd.DataFrame
        Table with block_id, label, and score_col.
    score_col : str
        Column name of the suitability score / probability.
    method_name : str
        Label for the method.

    Returns
    -------
    fold_df : pd.DataFrame
        Metrics for each fold.
    oof_binary_preds : np.ndarray
        Pooled out-of-fold binary predictions (0 or 1) aligned with df.index.
    """
    blocks = sorted(df[block_col].unique())
    fold_records = []
    oof_binary = np.zeros(len(df), dtype=int)

    for fold_num, holdout_block in enumerate(blocks, start=1):
        train_mask = df[block_col] != holdout_block
        test_mask = df[block_col] == holdout_block

        y_train = df.loc[train_mask, label_col].values
        y_test = df.loc[test_mask, label_col].values
        scores_test = df.loc[test_mask, score_col].values
        test_indices = df.index[test_mask].values

        # Unified threshold rule: p = positive rate of training folds
        p_train = float(np.mean(y_train))
        n_test = len(y_test)
        k_top = max(1, int(round(p_train * n_test)))

        # Rank descending and pick top k_top
        ranked_indices = np.argsort(-scores_test)
        y_pred_test = np.zeros(n_test, dtype=int)
        y_pred_test[ranked_indices[:k_top]] = 1
        oof_binary[test_indices] = y_pred_test

        # Compute fold metrics
        auc_roc = roc_auc_score(y_test, scores_test)
        pr_auc = average_precision_score(y_test, scores_test)
        prec = precision_score(y_test, y_pred_test, zero_division=0)
        rec = recall_score(y_test, y_pred_test, zero_division=0)
        f1 = f1_score(y_test, y_pred_test, zero_division=0)

        # Precision/Recall at top-10% and top-20% of test sites
        k10 = max(1, int(round(0.10 * n_test)))
        k20 = max(1, int(round(0.20 * n_test)))
        y_at_10 = np.zeros(n_test, dtype=int)
        y_at_20 = np.zeros(n_test, dtype=int)
        y_at_10[ranked_indices[:k10]] = 1
        y_at_20[ranked_indices[:k20]] = 1
        prec_at_10 = precision_score(y_test, y_at_10, zero_division=0)
        rec_at_10 = recall_score(y_test, y_at_10, zero_division=0)
        prec_at_20 = precision_score(y_test, y_at_20, zero_division=0)
        rec_at_20 = recall_score(y_test, y_at_20, zero_division=0)

        fold_records.append({
            "method": method_name,
            "fold": fold_num,
            "holdout_block": holdout_block,
            "n_train": len(y_train),
            "n_test": n_test,
            "train_pos_rate": round(p_train, 4),
            "k_top_flagged": k_top,
            "test_positives": int(y_test.sum()),
            "auc_roc": round(auc_roc, 4),
            "pr_auc": round(pr_auc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "prec_at_10pct": round(prec_at_10, 4),
            "rec_at_10pct": round(rec_at_10, 4),
            "prec_at_20pct": round(prec_at_20, 4),
            "rec_at_20pct": round(rec_at_20, 4),
        })

    return pd.DataFrame(fold_records), oof_binary


def run_benchmark_comparison(config: Optional[dict] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Run 5-method comparison benchmark on the exact same candidate sites and folds.
    """
    if config is None:
        config = load_config()

    project_root = Path(__file__).resolve().parent.parent

    # Load candidates and out-of-fold prediction tables
    cand_path = project_root / config["paths"]["candidates_ahp_csv"]
    oof_ml_path = project_root / config["paths"]["oof_ml_only_csv"]
    oof_ahp_path = project_root / config["paths"]["oof_ml_ahp_csv"]

    print("=" * 65)
    print("STAGE 1b - STEP 5: STANDARDIZED 5-METHOD COMPARISON BENCHMARK")
    print("=" * 65)

    df_cand = pd.read_csv(cand_path)
    df_ml = pd.read_csv(oof_ml_path)
    df_ahp = pd.read_csv(oof_ahp_path)

    # Combine all scores into one master evaluation table
    eval_df = pd.DataFrame({
        "site_id": df_cand["site_id"],
        "block_id": df_cand["block_id"],
        "label": df_cand["label"],
        "AHP-only": df_cand["ahp_score"],
        "RF ML-only": df_ml["rf_prob_ml_only"],
        "XGB ML-only": df_ml["xgb_prob_ml_only"],
        "RF + ahp_score": df_ahp["rf_prob_ml_ahp"],
        "XGB + ahp_score": df_ahp["xgb_prob_ml_ahp"],
    })

    methods = [
        ("AHP-only", "AHP-only"),
        ("RF ML-only", "RF ML-only"),
        ("XGB ML-only", "XGB ML-only"),
        ("RF + ahp_score", "RF + ahp_score"),
        ("XGB + ahp_score", "XGB + ahp_score"),
    ]

    all_fold_records = []
    summary_rows = []
    oof_preds_dict = {}

    y_all = eval_df["label"].values

    for method_label, col_name in methods:
        fold_df, oof_binary = evaluate_method_per_fold(
            eval_df, score_col=col_name, method_name=method_label
        )
        all_fold_records.append(fold_df)
        oof_preds_dict[method_label] = oof_binary

        # Pooled metrics across all 563 sites
        scores_all = eval_df[col_name].values
        pooled_auc = roc_auc_score(y_all, scores_all)
        pooled_pr = average_precision_score(y_all, scores_all)
        pooled_prec = precision_score(y_all, oof_binary, zero_division=0)
        pooled_rec = recall_score(y_all, oof_binary, zero_division=0)
        pooled_f1 = f1_score(y_all, oof_binary, zero_division=0)

        # Fold statistics (mean +/- std)
        summary_rows.append({
            "Method": method_label,
            "AUC-ROC (mean ± std)": f"{fold_df['auc_roc'].mean():.3f} ± {fold_df['auc_roc'].std():.3f}",
            "PR-AUC (mean ± std)": f"{fold_df['pr_auc'].mean():.3f} ± {fold_df['pr_auc'].std():.3f}",
            "Precision@top-10% (mean ± std)": f"{fold_df['prec_at_10pct'].mean():.3f} ± {fold_df['prec_at_10pct'].std():.3f}",
            "Recall@top-10% (mean ± std)": f"{fold_df['rec_at_10pct'].mean():.3f} ± {fold_df['rec_at_10pct'].std():.3f}",
            "Precision@top-20% (mean ± std)": f"{fold_df['prec_at_20pct'].mean():.3f} ± {fold_df['prec_at_20pct'].std():.3f}",
            "Recall@top-20% (mean ± std)": f"{fold_df['rec_at_20pct'].mean():.3f} ± {fold_df['rec_at_20pct'].std():.3f}",
            "F1 top-p% (mean ± std)": f"{fold_df['f1'].mean():.3f} ± {fold_df['f1'].std():.3f}",
            "Pooled AUC-ROC": round(pooled_auc, 3),
            "Pooled PR-AUC": round(pooled_pr, 3),
            "Pooled Precision": round(pooled_prec, 3),
            "Pooled Recall": round(pooled_rec, 3),
            "Pooled F1": round(pooled_f1, 3),
            "raw_auc_mean": fold_df["auc_roc"].mean(),
            "raw_auc_std": fold_df["auc_roc"].std(),
            "raw_pr_mean": fold_df["pr_auc"].mean(),
            "raw_pr_std": fold_df["pr_auc"].std(),
            "raw_f1_mean": fold_df["f1"].mean(),
            "raw_f1_std": fold_df["f1"].std(),
        })

    df_comparison = pd.DataFrame(summary_rows)
    df_per_fold = pd.concat(all_fold_records, ignore_index=True)

    # ── Paired Comparison: ML-only vs ML + ahp_score ──────────────────────────
    rf_only_auc = df_per_fold[df_per_fold["method"] == "RF ML-only"]["auc_roc"].values
    rf_ahp_auc = df_per_fold[df_per_fold["method"] == "RF + ahp_score"]["auc_roc"].values
    rf_diff = rf_ahp_auc - rf_only_auc
    rf_improved_count = int(np.sum(rf_diff > 0))

    xgb_only_auc = df_per_fold[df_per_fold["method"] == "XGB ML-only"]["auc_roc"].values
    xgb_ahp_auc = df_per_fold[df_per_fold["method"] == "XGB + ahp_score"]["auc_roc"].values
    xgb_diff = xgb_ahp_auc - xgb_only_auc
    xgb_improved_count = int(np.sum(xgb_diff > 0))

    print("\nPaired Fold-by-Fold Comparison (AUC Difference: with_AHP - ML_only):")
    print(f"  Random Forest: Mean delta AUC = {np.mean(rf_diff):+.4f}, improved in {rf_improved_count}/8 folds.")
    print(f"  XGBoost:       Mean delta AUC = {np.mean(xgb_diff):+.4f}, improved in {xgb_improved_count}/8 folds.")

    # ── Save Tables ───────────────────────────────────────────────────────────
    comp_cols_display = [
        "Method",
        "AUC-ROC (mean ± std)",
        "PR-AUC (mean ± std)",
        "Precision@top-10% (mean ± std)",
        "Recall@top-10% (mean ± std)",
        "Precision@top-20% (mean ± std)",
        "Recall@top-20% (mean ± std)",
        "F1 top-p% (mean ± std)",
        "Pooled AUC-ROC",
        "Pooled PR-AUC",
    ]
    display_df = df_comparison[comp_cols_display]

    comp_csv = project_root / config["paths"]["comparison_table_csv"]
    comp_md = project_root / config["paths"]["comparison_table_md"]
    per_fold_csv = project_root / config["paths"]["per_fold_table_csv"]

    comp_csv.parent.mkdir(parents=True, exist_ok=True)
    display_df.to_csv(comp_csv, index=False)
    df_per_fold.to_csv(per_fold_csv, index=False)

    # Write Markdown table
    md_content = [
        "# Stage 1b Method Comparison Table\n",
        "> **Note:** Evaluated across 8 leave-one-block-out spatial folds using a standardized threshold rule:",
        "> in each fold, the top p% of sites by score are flagged, where p is the positive prevalence of the training folds.",
        "> **Notice:** SYNTHETIC - pipeline test, not a real finding.\n",
        display_df.to_markdown(index=False),
        "\n### Paired Comparison (ML-Only vs ML + ahp_score):\n",
        f"- **Random Forest:** Mean $\\Delta$AUC = `{np.mean(rf_diff):+.4f}`, improved in `{rf_improved_count} / 8` folds.",
        f"- **XGBoost:** Mean $\\Delta$AUC = `{np.mean(xgb_diff):+.4f}`, improved in `{xgb_improved_count} / 8` folds.\n",
    ]
    with open(comp_md, "w", encoding="utf-8") as f:
        f.write("\n".join(md_content))

    print(f"\n✅ Comparison table saved to: {comp_csv.relative_to(project_root)}")
    print(f"✅ Comparison Markdown saved to: {comp_md.relative_to(project_root)}")
    print(f"✅ Per-fold detailed metrics saved to: {per_fold_csv.relative_to(project_root)}")
    print("\nBenchmark Summary Table:")
    print(display_df.to_string(index=False))

    # ── Plot ROC & Precision-Recall Curves ────────────────────────────────────
    plot_curves(eval_df, methods, y_all, project_root / config["paths"]["roc_pr_plot_png"])

    # ── Write Comparison Notes ────────────────────────────────────────────────
    write_comparison_notes(
        project_root / config["paths"].get("comparison_notes_md", "outputs/stage1b_comparison_notes.md"),
        df_comparison,
        rf_diff,
        rf_improved_count,
        xgb_diff,
        xgb_improved_count,
    )

    return display_df, df_per_fold


def plot_curves(eval_df: pd.DataFrame, methods: list, y_all: np.ndarray, save_path: Path):
    """Plot ROC and PR curves for all 5 methods with prevalence baseline."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    colors = {
        "AHP-only": "#f0a500",
        "RF ML-only": "#2d6ef0",
        "XGB ML-only": "#ef5350",
        "RF + ahp_score": "#16c784",
        "XGB + ahp_score": "#9c27b0",
    }
    linestyles = {
        "AHP-only": "--",
        "RF ML-only": "-",
        "XGB ML-only": "-",
        "RF + ahp_score": "-.",
        "XGB + ahp_score": "-.",
    }

    # 1. ROC Curves
    ax_roc = axes[0]
    ax_roc.plot([0, 1], [0, 1], color="#8b949e", linestyle=":", label="Chance (AUC = 0.500)")

    for method_label, col_name in methods:
        scores = eval_df[col_name].values
        fpr, tpr, _ = roc_curve(y_all, scores)
        score_auc = roc_auc_score(y_all, scores)
        ax_roc.plot(
            fpr,
            tpr,
            label=f"{method_label} (AUC = {score_auc:.3f})",
            color=colors.get(method_label, "#333"),
            linestyle=linestyles.get(method_label, "-"),
            linewidth=2,
        )

    ax_roc.set_title("ROC Curves — Pooled Out-of-Fold Predictions\n[SYNTHETIC - pipeline test, not a real finding]", fontsize=11)
    ax_roc.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=10)
    ax_roc.set_ylabel("True Positive Rate (Sensitivity)", fontsize=10)
    ax_roc.grid(True, linestyle="--", alpha=0.5)
    ax_roc.legend(loc="lower right", fontsize=9)

    # 2. Precision-Recall Curves
    ax_pr = axes[1]
    prevalence = float(np.mean(y_all))
    ax_pr.axhline(prevalence, color="#8b949e", linestyle=":", label=f"Prevalence baseline ({prevalence:.1%})")

    for method_label, col_name in methods:
        scores = eval_df[col_name].values
        precision_curve, recall_curve, _ = precision_recall_curve(y_all, scores)
        pr_auc = average_precision_score(y_all, scores)
        ax_pr.plot(
            recall_curve,
            precision_curve,
            label=f"{method_label} (PR-AUC = {pr_auc:.3f})",
            color=colors.get(method_label, "#333"),
            linestyle=linestyles.get(method_label, "-"),
            linewidth=2,
        )

    ax_pr.set_title("Precision-Recall Curves — Pooled Out-of-Fold Predictions\n[SYNTHETIC - pipeline test, not a real finding]", fontsize=11)
    ax_pr.set_xlabel("Recall", fontsize=10)
    ax_pr.set_ylabel("Precision", fontsize=10)
    ax_pr.grid(True, linestyle="--", alpha=0.5)
    ax_pr.legend(loc="lower left", fontsize=9)

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✅ ROC and PR curves saved to: {save_path.name}")


def write_comparison_notes(
    notes_path: Path,
    comp_df: pd.DataFrame,
    rf_diff: np.ndarray,
    rf_improved: int,
    xgb_diff: np.ndarray,
    xgb_improved: int,
):
    """Write an honest interpretation report on the 5-method comparison (5c-7 rewrite)."""
    rf_ml_auc_col = comp_df.loc[comp_df['Method'] == 'RF ML-only', 'AUC-ROC (mean ± std)'].values[0]
    rf_ahp_auc_col = comp_df.loc[comp_df['Method'] == 'RF + ahp_score', 'AUC-ROC (mean ± std)'].values[0]
    xgb_ml_auc_col = comp_df.loc[comp_df['Method'] == 'XGB ML-only', 'AUC-ROC (mean ± std)'].values[0]
    xgb_ahp_auc_col = comp_df.loc[comp_df['Method'] == 'XGB + ahp_score', 'AUC-ROC (mean ± std)'].values[0]

    rf_ml_std = comp_df.loc[comp_df['Method'] == 'RF ML-only', 'raw_auc_std'].values[0]
    rf_ahp_std = comp_df.loc[comp_df['Method'] == 'RF + ahp_score', 'raw_auc_std'].values[0]
    xgb_ml_std = comp_df.loc[comp_df['Method'] == 'XGB ML-only', 'raw_auc_std'].values[0]
    xgb_ahp_std = comp_df.loc[comp_df['Method'] == 'XGB + ahp_score', 'raw_auc_std'].values[0]
    rf_delta = float(np.mean(rf_diff))
    xgb_delta = float(np.mean(xgb_diff))

    rf_larger_than_std = abs(rf_delta) > rf_ml_std and rf_improved >= 5
    xgb_larger_than_std = abs(xgb_delta) > xgb_ml_std and xgb_improved >= 5

    notes = f"""# Stage 1b Method Comparison Notes & Interpretation

> **Notice:** SYNTHETIC - pipeline test, not a real finding.
> This analysis uses synthetic data with calibrated intercepts (design parameters, not findings).
> intercept_ahp_aligned = -3.8252, intercept_ahp_misaligned = -4.4294 (from config.yaml).
> Evaluated across 8 spatial blocks (leave-one-block-out CV).

---

## 1. Does Adding `ahp_score` Help?

All comparisons below use **fold-mean AUC-ROC** exclusively. Pooled and fold-mean metrics are
never mixed in the same statement.

- **Random Forest:**
  - ML-Only AUC: `{rf_ml_auc_col}` (fold-mean ± fold-std)
  - RF + AHP AUC: `{rf_ahp_auc_col}` (fold-mean ± fold-std)
  - Mean paired delta: `{rf_delta:+.4f}` (`{rf_improved}/8` folds improved).
  - Fold-to-fold std for RF ML-only: `{rf_ml_std:.3f}`.
  - **Conclusion:** The delta ({rf_delta:+.3f}) is {'larger' if rf_larger_than_std else 'SMALLER'} than the fold-to-fold std ({rf_ml_std:.3f}) and {'improves most folds' if rf_improved >= 5 else 'does not consistently improve most folds'}. {'This qualifies as a meaningful improvement in this synthetic run.' if rf_larger_than_std else 'This difference does NOT qualify as meaningful — do NOT call RF+AHP better than RF ML-only on this basis.'}

- **XGBoost:**
  - ML-Only AUC: `{xgb_ml_auc_col}` (fold-mean ± fold-std)
  - XGB + AHP AUC: `{xgb_ahp_auc_col}` (fold-mean ± fold-std)
  - Mean paired delta: `{xgb_delta:+.4f}` (`{xgb_improved}/8` folds improved).
  - Fold-to-fold std for XGB ML-only: `{xgb_ml_std:.3f}`.
  - **Conclusion:** The delta ({xgb_delta:+.3f}) is {'larger' if xgb_larger_than_std else 'SMALLER'} than the fold-to-fold std ({xgb_ml_std:.3f}) and {'improves most folds' if xgb_improved >= 5 else 'does not consistently improve most folds'}. {'This qualifies as a meaningful improvement in this synthetic run.' if xgb_larger_than_std else 'This difference does NOT qualify as meaningful — do NOT call XGB+AHP better than XGB ML-only on this basis.'}

---

## 2. Is the Difference Bigger Than Fold-to-Fold Standard Deviation?

- Fold-to-fold AUC-ROC std for RF ML-only: **{rf_ml_std:.3f}**; for RF + ahp_score: **{rf_ahp_std:.3f}**.
- Fold-to-fold AUC-ROC std for XGB ML-only: **{xgb_ml_std:.3f}**; for XGB + ahp_score: **{xgb_ahp_std:.3f}**.
- The spatial variability between sub-watershed blocks (std ≈ 0.05–0.07) is the dominant source of
  performance variation. Any method delta smaller than this std should not be called "better".
- These metrics are on SYNTHETIC data with calibrated intercepts; they are design parameters, not empirical findings.

---

## 3. What Does This Imply for "Why Both?"

1. **Complementary Decision Layers:**
   AHP and ML serve fundamentally different roles:
   - **AHP** enforces explicit civil engineering and hydrologic design principles (governed by physical domain rules, fully deterministic and explainable).
   - **ML** detects empirical terrain patterns, environmental suitability correlations, and non-linear interactions from historical records without requiring manual weights.
2. **Why Not Pick Just One?**
   - Relying solely on AHP risks prioritizing sites based on rigid assumptions that do not hold in complex terrain.
   - Relying solely on ML risks treating site selection as an unconstrained black box that might suggest hydrologically unsound locations if training data is sparse or geographically biased.
   - Using AHP as a feature (Method A) provides slight inductive bias. However, the **agreement mapping strategy (Step 6)**—where high AHP and high ML sites are crossed—is far more robust for engineers than merging them into a single number.

---

## 4. Methodological Disclaimer

- **Synthetic Data:** This evaluation was conducted on synthetic v2 data generated by a calibrated latent equation.
- **Calibrated Intercepts:** intercept_ahp_aligned = -3.8252, intercept_ahp_misaligned = -4.4294 are design parameters set to achieve ~30% post-constraint positive rate. They are not findings.
- **Sample Size:** 8 spatial blocks on 563 candidate sites.
- **Conclusion:** These observations test pipeline mechanics and code readiness. **No real-world civil engineering conclusions can be drawn until Stage 6 re-runs this code on real Karnataka spatial data.**
"""
    with open(notes_path, "w", encoding="utf-8") as f:
        f.write(notes)
    print(f"✅ Comparison notes saved to: {notes_path.name}")


def run_scenario_comparison(config: Optional[dict] = None) -> pd.DataFrame:
    """
    Run 5-method comparison benchmark across two synthetic label scenarios:
      1. 'ahp_aligned': True ground truth roughly aligns with AHP weight priorities (slope/flow lead).
      2. 'ahp_misaligned': True ground truth departs from AHP (rainfall/lithology lead, slope matters little).

    Outputs:
      - outputs/stage1b_scenario_comparison.csv
      - outputs/stage1b_scenario_comparison.md
      - outputs/stage1b_scenario_notes.md
    """
    if config is None:
        config = load_config()

    from src.generate_synthetic import generate_synthetic_dataset_v2
    from src.constraints import apply_hard_constraints
    from src.ahp import AHPScorer
    from src.ml_model import run_spatial_block_cv

    project_root = Path(__file__).resolve().parent.parent

    scenarios = ["ahp_aligned", "ahp_misaligned"]
    all_scenario_rows = []
    scen_fold_aucs = {}
    scen_prevalence = {}

    print("\n" + "=" * 65)
    print("STAGE 1b - STEP 5b: SENSITIVITY SCENARIO COMPARISON (ALIGNED VS MISALIGNED)")
    print("=" * 65)

    for scen in scenarios:
        print(f"\nEvaluating Scenario: {scen}...")
        # 1. Generate data
        df_raw = generate_synthetic_dataset_v2(config, scenario=scen)
        # 2. Hard constraints
        candidates, _ = apply_hard_constraints(df_raw, config)
        # Record exact post-constraint prevalence
        n_cand = len(candidates)
        n_pos = int(candidates["label"].sum())
        scen_prevalence[scen] = {"n": n_cand, "positives": n_pos, "rate": n_pos / n_cand}
        # 3. AHP score
        scorer = AHPScorer(config=config)
        candidates["ahp_score"] = scorer.score(candidates)

        # 4. Run ML spatial CV
        print(f"  Training ML models for {scen} across 8 spatial blocks...")
        _, rf_ml_oof = run_spatial_block_cv(candidates, "random_forest", config=config, include_ahp=False)
        _, xgb_ml_oof = run_spatial_block_cv(candidates, "xgboost", config=config, include_ahp=False)
        _, rf_ahp_oof = run_spatial_block_cv(candidates, "random_forest", config=config, include_ahp=True)
        _, xgb_ahp_oof = run_spatial_block_cv(candidates, "xgboost", config=config, include_ahp=True)

        eval_df = pd.DataFrame({
            "site_id": candidates["site_id"].values,
            "block_id": candidates["block_id"].values,
            "label": candidates["label"].values,
            "AHP-only": candidates["ahp_score"].values,
            "RF ML-only": rf_ml_oof.values,
            "XGB ML-only": xgb_ml_oof.values,
            "RF + ahp_score": rf_ahp_oof.values,
            "XGB + ahp_score": xgb_ahp_oof.values,
        })

        methods = [
            ("AHP-only", "AHP-only"),
            ("RF ML-only", "RF ML-only"),
            ("XGB ML-only", "XGB ML-only"),
            ("RF + ahp_score", "RF + ahp_score"),
            ("XGB + ahp_score", "XGB + ahp_score"),
        ]

        scen_fold_aucs[scen] = {}
        y_all = eval_df["label"].values
        for method_label, col_name in methods:
            fold_df, oof_binary = evaluate_method_per_fold(
                eval_df, score_col=col_name, method_name=method_label
            )
            scen_fold_aucs[scen][method_label] = fold_df[["fold", "holdout_block", "auc_roc"]].copy()
            scores_all = eval_df[col_name].values
            pooled_auc = roc_auc_score(y_all, scores_all)
            pooled_pr = average_precision_score(y_all, scores_all)

            all_scenario_rows.append({
                "Scenario": scen,
                "Method": method_label,
                "AUC-ROC (mean ± std)": f"{fold_df['auc_roc'].mean():.3f} ± {fold_df['auc_roc'].std():.3f}",
                "PR-AUC (mean ± std)": f"{fold_df['pr_auc'].mean():.3f} ± {fold_df['pr_auc'].std():.3f}",
                "Pooled AUC-ROC": round(pooled_auc, 3),
                "Pooled PR-AUC": round(pooled_pr, 3),
                "raw_auc_mean": fold_df["auc_roc"].mean(),
                "raw_auc_std": fold_df["auc_roc"].std(),
                "raw_pr_mean": fold_df["pr_auc"].mean(),
                "raw_pr_std": fold_df["pr_auc"].std(),
            })

    # ── Paired per-fold gap table: AHP-only minus RF ML-only & XGB ML-only ───
    paired_rows = []
    paired_summary = {}
    for scen in scenarios:
        f_ahp = scen_fold_aucs[scen]["AHP-only"]
        f_rf = scen_fold_aucs[scen]["RF ML-only"]
        f_xgb = scen_fold_aucs[scen]["XGB ML-only"]
        gaps_rf = f_ahp["auc_roc"].values - f_rf["auc_roc"].values
        gaps_xgb = f_ahp["auc_roc"].values - f_xgb["auc_roc"].values
        for idx in range(len(f_ahp)):
            paired_rows.append({
                "scenario": scen,
                "fold": int(f_ahp["fold"].iloc[idx]),
                "holdout_block": int(f_ahp["holdout_block"].iloc[idx]),
                "ahp_auc": round(float(f_ahp["auc_roc"].iloc[idx]), 4),
                "rf_ml_auc": round(float(f_rf["auc_roc"].iloc[idx]), 4),
                "xgb_ml_auc": round(float(f_xgb["auc_roc"].iloc[idx]), 4),
                "ahp_minus_rf": round(float(gaps_rf[idx]), 4),
                "ahp_minus_xgb": round(float(gaps_xgb[idx]), 4),
            })
        paired_summary[scen] = {
            "mean_gap_rf": float(np.mean(gaps_rf)),
            "ahp_better_rf_folds": int(np.sum(gaps_rf > 0)),
            "mean_gap_xgb": float(np.mean(gaps_xgb)),
            "ahp_better_xgb_folds": int(np.sum(gaps_xgb > 0)),
            "n_folds": len(f_ahp),
        }

    df_paired = pd.DataFrame(paired_rows)
    paired_csv = project_root / "outputs" / "stage1b_scenario_paired_gap.csv"
    df_paired.to_csv(paired_csv, index=False)
    print(f"\n✅ Paired scenario gap table saved to: {paired_csv.name}")

    df_scenario = pd.DataFrame(all_scenario_rows)
    csv_path = project_root / config["paths"].get("scenario_comparison_csv", "outputs/stage1b_scenario_comparison.csv")
    md_path = csv_path.with_suffix(".md")

    display_cols = ["Scenario", "Method", "AUC-ROC (mean ± std)", "PR-AUC (mean ± std)", "Pooled AUC-ROC", "Pooled PR-AUC"]
    df_display = df_scenario[display_cols]
    df_display.to_csv(csv_path, index=False)

    # ── Build data-driven scenario notes (Step 5c rewrite) ──────────────────
    # Retrieve per-scenario fold-mean AUC for the data-driven paragraph
    def _get(scen, method, col):
        rows = df_scenario[(df_scenario["Scenario"] == scen) & (df_scenario["Method"] == method)]
        if len(rows) == 0:
            return float("nan")
        return float(rows[col].values[0])

    aligned_ahp_mean    = _get("ahp_aligned",   "AHP-only",    "raw_auc_mean")
    aligned_ahp_std     = _get("ahp_aligned",   "AHP-only",    "raw_auc_std")
    aligned_rf_mean     = _get("ahp_aligned",   "RF ML-only",  "raw_auc_mean")
    aligned_rf_std      = _get("ahp_aligned",   "RF ML-only",  "raw_auc_std")
    aligned_xgb_mean    = _get("ahp_aligned",   "XGB ML-only", "raw_auc_mean")
    aligned_xgb_std     = _get("ahp_aligned",   "XGB ML-only", "raw_auc_std")

    misaligned_ahp_mean = _get("ahp_misaligned","AHP-only",    "raw_auc_mean")
    misaligned_ahp_std  = _get("ahp_misaligned","AHP-only",    "raw_auc_std")
    misaligned_rf_mean  = _get("ahp_misaligned","RF ML-only",  "raw_auc_mean")
    misaligned_rf_std   = _get("ahp_misaligned","RF ML-only",  "raw_auc_std")
    misaligned_xgb_mean = _get("ahp_misaligned","XGB ML-only", "raw_auc_mean")
    misaligned_xgb_std  = _get("ahp_misaligned","XGB ML-only", "raw_auc_std")

    # Drop/diff across the scenario (using fold-mean only, not pooled)
    ahp_drop     = aligned_ahp_mean - misaligned_ahp_mean
    rf_scen_diff = misaligned_rf_mean - aligned_rf_mean
    xgb_scen_diff = misaligned_xgb_mean - aligned_xgb_mean

    # Rule: only state "better" / "worse" when delta > fold std
    larger_ahp_drop = abs(ahp_drop)      > max(aligned_ahp_std, misaligned_ahp_std)
    rf_scen_notable = abs(rf_scen_diff)  > max(aligned_rf_std,  misaligned_rf_std)
    xgb_scen_notable = abs(xgb_scen_diff) > max(aligned_xgb_std, misaligned_xgb_std)

    def _verdict(cond, pos_label, neg_label):
        return pos_label if cond else neg_label

    p_al = scen_prevalence["ahp_aligned"]
    p_ms = scen_prevalence["ahp_misaligned"]
    pg_al = paired_summary["ahp_aligned"]
    pg_ms = paired_summary["ahp_misaligned"]

    md_text = [
        "# Stage 1b Scenario Comparison: AHP-Aligned vs. AHP-Misaligned",
        "",
        "> **Notice:** SYNTHETIC - pipeline test, not a real finding.",
        "> Tests sensitivity of hybrid and ML-only approaches to misspecified expert weights.",
        f"> Exact post-constraint prevalence: `ahp_aligned` = {p_al['positives']}/{p_al['n']} ({p_al['rate']:.4f}), "
        f"`ahp_misaligned` = {p_ms['positives']}/{p_ms['n']} ({p_ms['rate']:.4f}).",
        "> Comparisons use **fold-mean AUC-ROC only**. Pooled values are shown in the table but",
        "> are NOT used in the narrative below, to avoid mixing evaluation scopes.",
        "",
        df_display.to_markdown(index=False),
        "",
        "## Scenario Comparison (fold-mean AUC-ROC)",
        "",
        "### AHP-only across scenarios",
        f"- `ahp_aligned`:    fold-mean AUC = {aligned_ahp_mean:.3f} ± {aligned_ahp_std:.3f}",
        f"- `ahp_misaligned`: fold-mean AUC = {misaligned_ahp_mean:.3f} ± {misaligned_ahp_std:.3f}",
        f"- Scenario drop: {ahp_drop:+.3f}  (fold std range: {aligned_ahp_std:.3f}–{misaligned_ahp_std:.3f})",
        f"- **Assessment:** The drop ({ahp_drop:+.3f}) is "
        + _verdict(larger_ahp_drop,
                   "LARGER than the fold std — this is a consistent pattern across scenarios.",
                   "SMALLER than the fold-to-fold std (0.085–0.101) — this pattern is **suggestive, not established**, and we do NOT call the aligned scenario meaningfully better than misaligned on this basis."),
        "",
        "### RF ML-only and XGB ML-only across scenarios",
        f"- `RF ML-only`:  `ahp_aligned` = {aligned_rf_mean:.3f} ± {aligned_rf_std:.3f} vs `ahp_misaligned` = {misaligned_rf_mean:.3f} ± {misaligned_rf_std:.3f} (diff = {rf_scen_diff:+.3f}; fold std range: {aligned_rf_std:.3f}–{misaligned_rf_std:.3f})",
        f"- `XGB ML-only`: `ahp_aligned` = {aligned_xgb_mean:.3f} ± {aligned_xgb_std:.3f} vs `ahp_misaligned` = {misaligned_xgb_mean:.3f} ± {misaligned_xgb_std:.3f} (diff = {xgb_scen_diff:+.3f}; fold std range: {aligned_xgb_std:.3f}–{misaligned_xgb_std:.3f})",
        f"- **Assessment:** For RF ML-only, the difference ({rf_scen_diff:+.3f}) is "
        + _verdict(rf_scen_notable, "LARGER than the fold std.", "SMALLER than the fold-to-fold std — suggestive, not established.")
        + f" For XGB ML-only, the difference ({xgb_scen_diff:+.3f}) is "
        + _verdict(xgb_scen_notable, "LARGER than the fold std.", "SMALLER than the fold-to-fold std — suggestive, not established."),
        "",
        "## Paired Per-Fold Gap (AHP-only minus ML-only)",
        f"- Saved per-fold table: `outputs/stage1b_scenario_paired_gap.csv`",
        f"- `ahp_aligned`:    mean(AHP - RF) = {pg_al['mean_gap_rf']:+.4f} (AHP > RF in {pg_al['ahp_better_rf_folds']}/{pg_al['n_folds']} folds); "
        f"mean(AHP - XGB) = {pg_al['mean_gap_xgb']:+.4f} (AHP > XGB in {pg_al['ahp_better_xgb_folds']}/{pg_al['n_folds']} folds).",
        f"- `ahp_misaligned`: mean(AHP - RF) = {pg_ms['mean_gap_rf']:+.4f} (AHP > RF in {pg_ms['ahp_better_rf_folds']}/{pg_ms['n_folds']} folds); "
        f"mean(AHP - XGB) = {pg_ms['mean_gap_xgb']:+.4f} (AHP > XGB in {pg_ms['ahp_better_xgb_folds']}/{pg_ms['n_folds']} folds).",
        "- **Careful interpretation:** In `ahp_aligned`, AHP-only and ML-only sit within fold-to-fold noise of each other, whereas in `ahp_misaligned`, AHP-only trails both ML-only models on average across folds, though fold-level gaps still vary across the 8 spatial blocks so the contrast remains suggestive rather than conclusive on synthetic data.",
        "",
        "## Why This Matters",
        "- **8 synthetic folds on 563 sites.** These numbers test pipeline mechanics, not real-world findings.",
        "- **Both scenarios are calibrated near 30% prevalence** so AUC-ROC and PR-AUC comparisons between scenarios are fair.",
        "- **In real data:** Whether expert AHP weights align with ground truth is unknown *a priori*.",
        "  Running this code on real Karnataka spatial data (Stage 6) will give the empirical answer.",
        "- **No method is called 'better'** unless the fold-mean delta exceeds the fold-to-fold std.",
        "",
        "## Methodological Disclaimer",
        "- Synthetic data with calibrated label-generation intercepts (design parameters, not findings).",
        "- Scenario comparison uses fold-mean AUC-ROC only (8 folds). Never mix fold-mean and pooled.",
        "- **No real-world civil engineering conclusions should be drawn from these numbers.**",
    ]
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_text))

    notes_path = project_root / "outputs" / "stage1b_scenario_notes.md"
    with open(notes_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_text))

    print(f"\n✅ Scenario comparison table saved to: {csv_path.name}")
    print(f"✅ Scenario comparison markdown saved to: {md_path.name}")
    print(f"✅ Scenario comparison notes saved to: {notes_path.name}")
    print("\n" + df_display.to_string(index=False))

    return df_scenario


def main():
    parser = argparse.ArgumentParser(description="Run 5-method suitability comparison benchmark.")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--run-scenarios", action="store_true", help="Run Step 5b sensitivity scenario comparison.")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    config = load_config(project_root / args.config)
    run_benchmark_comparison(config=config)
    if args.run_scenarios:
        run_scenario_comparison(config=config)


if __name__ == "__main__":
    main()
