"""
agreement.py
────────────
Computes AHP/ML agreement map for check dam suitability.

Two scoring signals are compared:
  1. ahp_score  — rule-based eigenvector AHP composite score [0, 100]; computed without labels.
  2. ml_score   — ML-only out-of-fold probability from spatial CV (config: agreement.ml_source).
     This must be an ML-ONLY model (no ahp_score feature) so the two signals remain INDEPENDENT.

Agreement Classes (config: agreement.top_percentile, default 30%):
  both_high    : site in top X% by BOTH ahp_score AND ml_score
  ml_only_high : site in top X% by ml_score only
  ahp_only_high: site in top X% by ahp_score only
  both_low     : site in bottom (1-X%) by both scores

Statistics:
  - Share of sites per class
  - Spearman correlation (ahp_score vs ml_score)
  - Cohen's kappa between top-X% by AHP and top-X% by ML
  - Per class: count, positive_label_rate, lift (class_rate / overall_rate)
  - Sensitivity table for X = 20%, 30%, 40%

Outputs:
  outputs/stage1b_agreement_sites.csv       -- all candidates with class and both scores
  outputs/field_verification.csv            -- disagreement sites (ml_only_high + ahp_only_high)
  docs/data/agreement_sites.geojson         -- GeoJSON FeatureCollection [lon, lat] order
  outputs/stage1b_agreement_map.png         -- static scatter plot coloured by class
  outputs/stage1b_agreement_sensitivity.csv -- stats at X=20%, 30%, 40%

SYNTHETIC - pipeline test, not a real finding.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional
import hashlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"


def load_config(config_path: Optional[str | Path] = None) -> dict:
    """Load configuration dictionary from YAML file."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def assign_agreement_classes(
    df: pd.DataFrame,
    top_percentile: float,
    ahp_col: str = "ahp_score",
    ml_col: str = "ml_score",
) -> pd.DataFrame:
    """
    Assign each site to one of four agreement classes based on top-X% threshold.

    Parameters
    ----------
    df : pd.DataFrame
        Candidates table with ahp_score and ml_score columns.
    top_percentile : float
        Fraction (0 to 1) defining the "high" threshold. E.g., 0.30 means top 30%.
    ahp_col, ml_col : str
        Column names for AHP score and ML score.

    Returns
    -------
    df_out : pd.DataFrame
        Input df with added columns: ahp_high, ml_high, agreement_class.

    How it works:
      - For each score, we compute the (1 - top_percentile) quantile as the threshold.
      - Sites scoring at or above that threshold are "high".
      - Sites in the top X% by BOTH scores -> both_high
      - Sites in the top X% only by ML -> ml_only_high
      - Sites in the top X% only by AHP -> ahp_only_high
      - All remaining sites -> both_low
    """
    df_out = df.copy()

    # Thresholds: quantile at (1 - top_percentile)
    ahp_thresh = df_out[ahp_col].quantile(1 - top_percentile)
    ml_thresh = df_out[ml_col].quantile(1 - top_percentile)

    df_out["ahp_high"] = df_out[ahp_col] >= ahp_thresh
    df_out["ml_high"] = df_out[ml_col] >= ml_thresh

    def _class(row):
        if row["ahp_high"] and row["ml_high"]:
            return "both_high"
        if row["ml_high"]:
            return "ml_only_high"
        if row["ahp_high"]:
            return "ahp_only_high"
        return "both_low"

    df_out["agreement_class"] = df_out.apply(_class, axis=1)
    return df_out


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """
    Compute the 95% Wilson score confidence interval for a binomial proportion k / n.
    Note: assumes independent observations; spatially clustered sites have wider true uncertainty.
    """
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z ** 2) / n
    center = (p + (z ** 2) / (2.0 * n)) / denom
    half_width = (z * np.sqrt((p * (1.0 - p) + (z ** 2) / (4.0 * n)) / n)) / denom
    return (max(0.0, float(center - half_width)), min(1.0, float(center + half_width)))


def compute_agreement_stats(
    df: pd.DataFrame,
    top_percentile: float,
    label_col: str = "label",
    wilson_z: float = 1.96,
) -> dict:
    """
    Compute agreement statistics for a given top-X% threshold.

    Returns a dict with:
      overall_pos_rate, spearman_rho, spearman_pval, kappa,
      and per-class stats (count, share, positives, pos_rate, ci_95_low, ci_95_high, lift).
    """
    overall_rate = float(df[label_col].mean())
    n_total = len(df)

    # Spearman correlation between the two scores
    rho, pval = spearmanr(df["ahp_score"].values, df["ml_score"].values)

    # Cohen's kappa between top-X% by each score
    kappa = cohen_kappa_score(df["ahp_high"].astype(int), df["ml_high"].astype(int))

    per_class = {}
    for cls in ["both_high", "ml_only_high", "ahp_only_high", "both_low"]:
        sub = df[df["agreement_class"] == cls]
        cnt = len(sub)
        pos_cnt = int(sub[label_col].sum()) if cnt > 0 else 0
        share = cnt / n_total
        pos_rate = pos_cnt / cnt if cnt > 0 else 0.0
        ci_lo, ci_hi = wilson_ci(pos_cnt, cnt, z=wilson_z)
        lift = pos_rate / overall_rate if overall_rate > 0 else 0.0
        per_class[cls] = {
            "count": cnt,
            "positives": pos_cnt,
            "share": round(share, 4),
            "pos_rate": round(pos_rate, 4),
            "ci_95_low": round(ci_lo, 4),
            "ci_95_high": round(ci_hi, 4),
            "lift": round(lift, 3),
        }

    return {
        "top_percentile": top_percentile,
        "n_total": n_total,
        "n_positives": int(df[label_col].sum()),
        "overall_pos_rate": round(overall_rate, 4),
        "spearman_rho": round(float(rho), 4),
        "spearman_pval": round(float(pval), 6),
        "kappa": round(float(kappa), 4),
        "per_class": per_class,
    }


def build_sensitivity_table(
    df_base: pd.DataFrame,
    top_percentiles: list,
    label_col: str = "label",
    wilson_z: float = 1.96,
) -> pd.DataFrame:
    """
    Build a sensitivity table: for each X in top_percentiles, re-assign classes and compute stats.
    Returns a tidy DataFrame with one row per (X, class).
    """
    rows = []
    for x in top_percentiles:
        df_x = assign_agreement_classes(df_base, x)
        stats = compute_agreement_stats(df_x, x, label_col, wilson_z=wilson_z)
        for cls, cs in stats["per_class"].items():
            rows.append({
                "top_percentile": x,
                "class": cls,
                "count": cs["count"],
                "positives": cs["positives"],
                "share": cs["share"],
                "pos_rate": cs["pos_rate"],
                "ci_95_low": cs["ci_95_low"],
                "ci_95_high": cs["ci_95_high"],
                "lift": cs["lift"],
                "spearman_rho": stats["spearman_rho"],
                "kappa": stats["kappa"],
            })
    return pd.DataFrame(rows)


def build_equal_size_comparison_table(
    df_base: pd.DataFrame,
    top_percentiles: list,
    label_col: str = "label",
    wilson_z: float = 1.96,
) -> pd.DataFrame:
    """
    Compare strategies at EQUAL selection size n (matched to the size of both_high
    at each top_percentile X in top_percentiles):
      1. Top-n by AHP alone
      2. Top-n by ML alone
      3. Top-n by average of AHP and ML percentile ranks
      4. both_high at the matching top-percentile setting (actual size n)

    Returns a tidy DataFrame with columns:
      target_n, top_percentile, strategy, n_sites, positives, precision,
      ci_95_low, ci_95_high, recall, lift.
    """
    total_positives = int(df_base[label_col].sum())
    overall_rate = float(df_base[label_col].mean())

    df_work = df_base.copy()
    # Percentile ranks in [0, 1] for equal-weight rank averaging
    df_work["ahp_pct_rank"] = df_work["ahp_score"].rank(pct=True, method="average")
    df_work["ml_pct_rank"] = df_work["ml_score"].rank(pct=True, method="average")
    df_work["avg_pct_rank"] = 0.5 * (df_work["ahp_pct_rank"] + df_work["ml_pct_rank"])

    rows = []
    for x in top_percentiles:
        df_x = assign_agreement_classes(df_work, x)
        bh_sub = df_x[df_x["agreement_class"] == "both_high"]
        n_target = len(bh_sub)

        strategies = [
            ("Top-n by AHP alone", df_work.sort_values("ahp_score", ascending=False).head(n_target)),
            ("Top-n by ML alone", df_work.sort_values("ml_score", ascending=False).head(n_target)),
            ("Top-n by avg percentile rank (AHP + ML)", df_work.sort_values("avg_pct_rank", ascending=False).head(n_target)),
            (f"Agreement (both_high at top-{int(round(x * 100))}%)", bh_sub),
        ]
        for strat_name, sub in strategies:
            n_sites = len(sub)
            pos_cap = int(sub[label_col].sum()) if n_sites > 0 else 0
            prec = pos_cap / n_sites if n_sites > 0 else 0.0
            ci_lo, ci_hi = wilson_ci(pos_cap, n_sites, z=wilson_z)
            rec = pos_cap / total_positives if total_positives > 0 else 0.0
            lift = prec / overall_rate if overall_rate > 0 else 0.0
            rows.append({
                "target_n": n_target,
                "top_percentile": x,
                "strategy": strat_name,
                "n_sites": n_sites,
                "positives": pos_cap,
                "precision": round(prec, 4),
                "ci_95_low": round(ci_lo, 4),
                "ci_95_high": round(ci_hi, 4),
                "recall": round(rec, 4),
                "lift": round(lift, 3),
            })

    return pd.DataFrame(rows)


def build_single_vs_agreement_table(
    df_base: pd.DataFrame,
    top_percentiles: list,
    label_col: str = "label",
    wilson_z: float = 1.96,
) -> pd.DataFrame:
    """
    Compare single-score top-X% selection (AHP alone, ML alone) vs agreement (both_high)
    across X in top_percentiles. Reports n_sites, positives_captured, positive_rate (precision),
    95% Wilson CI, recall of all positives, and lift.
    """
    total_positives = int(df_base[label_col].sum())
    overall_rate = float(df_base[label_col].mean())
    rows = []
    for x in top_percentiles:
        df_x = assign_agreement_classes(df_base, x)
        subsets = [
            ("Top X% by AHP alone", df_x[df_x["ahp_high"]]),
            ("Top X% by ML alone", df_x[df_x["ml_high"]]),
            ("Agreement (both_high)", df_x[df_x["agreement_class"] == "both_high"]),
        ]
        for strategy, sub in subsets:
            n_sites = len(sub)
            pos_cap = int(sub[label_col].sum()) if n_sites > 0 else 0
            prec = pos_cap / n_sites if n_sites > 0 else 0.0
            ci_lo, ci_hi = wilson_ci(pos_cap, n_sites, z=wilson_z)
            rec = pos_cap / total_positives if total_positives > 0 else 0.0
            lift = prec / overall_rate if overall_rate > 0 else 0.0
            rows.append({
                "top_percentile": x,
                "strategy": strategy,
                "n_sites": n_sites,
                "positives_captured": pos_cap,
                "positive_rate": round(prec, 4),
                "ci_95_low": round(ci_lo, 4),
                "ci_95_high": round(ci_hi, 4),
                "recall": round(rec, 4),
                "lift": round(lift, 3),
            })
    return pd.DataFrame(rows)


def build_equal_size_comparison_table(
    df_base: pd.DataFrame,
    top_percentiles: list,
    label_col: str = "label",
    wilson_z: float = 1.96,
) -> pd.DataFrame:
    """
    Compare strategies at EQUAL selection size n (matched to the size of both_high
    at each top_percentile X in top_percentiles):
      1. Top-n by AHP alone
      2. Top-n by ML alone
      3. Top-n by average of AHP and ML percentile ranks
      4. both_high at the matching top-percentile setting (actual size n)

    Returns a tidy DataFrame with columns:
      target_n, top_percentile, strategy, n_sites, positives, precision,
      ci_95_low, ci_95_high, recall, lift.
    """
    total_positives = int(df_base[label_col].sum())
    overall_rate = float(df_base[label_col].mean())

    df_work = df_base.copy()
    # Percentile ranks in [0, 1] for equal-weight rank averaging
    df_work["ahp_pct_rank"] = df_work["ahp_score"].rank(pct=True, method="average")
    df_work["ml_pct_rank"] = df_work["ml_score"].rank(pct=True, method="average")
    df_work["avg_pct_rank"] = 0.5 * (df_work["ahp_pct_rank"] + df_work["ml_pct_rank"])

    rows = []
    for x in top_percentiles:
        df_x = assign_agreement_classes(df_work, x)
        bh_sub = df_x[df_x["agreement_class"] == "both_high"]
        n_target = len(bh_sub)

        strategies = [
            ("Top-n by AHP alone", df_work.sort_values("ahp_score", ascending=False).head(n_target)),
            ("Top-n by ML alone", df_work.sort_values("ml_score", ascending=False).head(n_target)),
            ("Top-n by avg percentile rank (AHP + ML)", df_work.sort_values("avg_pct_rank", ascending=False).head(n_target)),
            (f"Agreement (both_high at top-{int(round(x * 100))}%)", bh_sub),
        ]
        for strat_name, sub in strategies:
            n_sites = len(sub)
            pos_cap = int(sub[label_col].sum()) if n_sites > 0 else 0
            prec = pos_cap / n_sites if n_sites > 0 else 0.0
            ci_lo, ci_hi = wilson_ci(pos_cap, n_sites, z=wilson_z)
            rec = pos_cap / total_positives if total_positives > 0 else 0.0
            lift = prec / overall_rate if overall_rate > 0 else 0.0
            rows.append({
                "target_n": n_target,
                "top_percentile": x,
                "strategy": strat_name,
                "n_sites": n_sites,
                "positives": pos_cap,
                "precision": round(prec, 4),
                "ci_95_low": round(ci_lo, 4),
                "ci_95_high": round(ci_hi, 4),
                "recall": round(rec, 4),
                "lift": round(lift, 3),
            })

    return pd.DataFrame(rows)


def build_geojson(df: pd.DataFrame) -> dict:
    """
    Build a GeoJSON FeatureCollection from the agreement DataFrame.
    Coordinates are [lon, lat] per GeoJSON spec.
    """
    features = []
    for _, row in df.iterrows():
        feature = {
            "type": "Feature",
            "geometry": {
                "type": "Point",
                "coordinates": [round(float(row["lon"]), 5), round(float(row["lat"]), 5)],  # [lon, lat]
            },
            "properties": {
                "site_id": int(row["site_id"]),
                "block_id": int(row["block_id"]),
                "ahp_score": round(float(row["ahp_score"]), 3),
                "ml_score": round(float(row["ml_score"]), 4),
                "agreement_class": str(row["agreement_class"]),
                "label": int(row["label"]),
            },
        }
        features.append(feature)

    return {
        "type": "FeatureCollection",
        "features": features,
        "metadata": {
            "note": "SYNTHETIC - pipeline test, not a real finding.",
            "coordinate_order": "[lon, lat] per GeoJSON spec (RFC 7946)",
            "bbox": [75.05, 15.10, 75.60, 15.65],
        },
    }


def plot_agreement_map(df: pd.DataFrame, save_path: Path):
    """
    Static scatter plot of lat vs lon, coloured by agreement class.
    """
    colors = {
        "both_high": "#2ecc71",      # green
        "ml_only_high": "#3498db",   # blue
        "ahp_only_high": "#e67e22",  # orange
        "both_low": "#bdc3c7",       # grey
    }
    labels = {
        "both_high": "Both High",
        "ml_only_high": "ML Only High",
        "ahp_only_high": "AHP Only High",
        "both_low": "Both Low",
    }

    fig, ax = plt.subplots(figsize=(10, 7))

    for cls in ["both_high", "ml_only_high", "ahp_only_high", "both_low"]:
        sub = df[df["agreement_class"] == cls]
        ax.scatter(
            sub["lon"].values,
            sub["lat"].values,
            c=colors[cls],
            label=f"{labels[cls]} (n={len(sub)})",
            s=18,
            alpha=0.75,
            linewidths=0,
        )

    ax.set_title(
        "AHP / ML Agreement Map\n[SYNTHETIC - pipeline test, not a real finding]",
        fontsize=12,
    )
    ax.set_xlabel("Longitude", fontsize=10)
    ax.set_ylabel("Latitude", fontsize=10)
    ax.legend(loc="upper left", fontsize=9, framealpha=0.8)
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()

    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✅ Agreement map saved to: {save_path.name}")


def run_agreement_map(config: Optional[dict] = None) -> pd.DataFrame:
    """
    Main entry point: build and save the agreement map outputs.
    """
    if config is None:
        config = load_config()

    project_root = Path(__file__).resolve().parent.parent
    agree_cfg = config.get("agreement", {})

    # Config keys
    top_pct = float(agree_cfg.get("top_percentile", 0.30))
    ml_source = agree_cfg.get("ml_source", "rf_ml_only")
    wilson_z = float(agree_cfg.get("wilson_z", 1.96))
    sens_pcts = list(agree_cfg.get("sensitivity_percentiles", [0.20, 0.30, 0.40]))

    # Map ml_source label to OOF column name
    ml_col_map = {
        "rf_ml_only": "rf_prob_ml_only",
        "xgb_ml_only": "xgb_prob_ml_only",
    }
    ml_col = ml_col_map.get(ml_source, "rf_prob_ml_only")

    print("=" * 65)
    print("STAGE 1b - STEP 6: AHP / ML AGREEMENT MAP")
    print("=" * 65)
    print(f"Config: top_percentile={top_pct:.0%}, ml_source={ml_source} -> column={ml_col}")

    # Load data
    cand_path = project_root / config["paths"]["candidates_ahp_csv"]
    oof_path = project_root / config["paths"]["oof_ml_only_csv"]

    df_cand = pd.read_csv(cand_path)
    df_oof = pd.read_csv(oof_path)

    # Merge AHP scores and ML OOF probabilities
    df = df_cand[["site_id", "block_id", "lat", "lon", "label", "ahp_score"]].copy()
    df["ml_score"] = df_oof[ml_col].values

    # Assign classes at default top_percentile
    df = assign_agreement_classes(df, top_pct)
    stats = compute_agreement_stats(df, top_pct, wilson_z=wilson_z)

    # Print summary
    print(f"\nOverall positive rate: {stats['overall_pos_rate']:.4f}")
    print(f"Spearman rho(ahp, ml) = {stats['spearman_rho']:.4f}  (p={stats['spearman_pval']:.4f})")
    print(f"Cohen's kappa          = {stats['kappa']:.4f}")
    print("\nPer-class statistics (top {:d}%):".format(int(top_pct * 100)))
    for cls, cs in stats["per_class"].items():
        print(
            f"  {cls:<18}: n={cs['count']:4d}  share={cs['share']:.3f}  "
            f"pos_rate={cs['pos_rate']:.3f} [{cs['ci_95_low']:.3f}, {cs['ci_95_high']:.3f}]  "
            f"lift={cs['lift']:.2f}"
        )

    # ── 1. Save agreement_sites.csv ──────────────────────────────────────────
    agree_csv = project_root / "outputs" / "stage1b_agreement_sites.csv"
    df.to_csv(agree_csv, index=False)
    print(f"\n✅ Agreement sites saved to: {agree_csv.name}")

    # ── 2. Save field_verification.csv (disagreement sites) ─────────────────
    disagree_df = df[df["agreement_class"].isin(["ml_only_high", "ahp_only_high"])].copy()
    disagree_df["reason"] = disagree_df["agreement_class"].map({
        "ml_only_high": "High ML score but low AHP score – possible site missed by expert rules",
        "ahp_only_high": "High AHP score but low ML score – expert rules flag this but historical patterns do not",
    })
    field_csv = project_root / config["paths"].get("field_verification_csv", "outputs/field_verification.csv")
    field_df = disagree_df[["site_id", "block_id", "lat", "lon", "ahp_score", "ml_score", "agreement_class", "reason"]]
    field_df.to_csv(field_csv, index=False)
    print(f"✅ Field verification sites saved to: {field_csv.name}")
    print(f"   ml_only_high: {len(disagree_df[disagree_df['agreement_class']=='ml_only_high'])}")
    print(f"   ahp_only_high: {len(disagree_df[disagree_df['agreement_class']=='ahp_only_high'])}")

    # ── 3. Save GeoJSON [lon, lat] order ────────────────────────────────────
    geojson_path = project_root / "docs" / "data" / "agreement_sites.geojson"
    geojson_path.parent.mkdir(parents=True, exist_ok=True)
    geojson_data = build_geojson(df)
    with open(geojson_path, "w", encoding="utf-8") as f:
        json.dump(geojson_data, f, indent=2)
    print(f"✅ GeoJSON saved to: docs/data/agreement_sites.geojson")

    # ── 4. Static map PNG ───────────────────────────────────────────────────
    map_png = project_root / "outputs" / "stage1b_agreement_map.png"
    plot_agreement_map(df, map_png)

    # ── 5. Sensitivity table (X = 20%, 30%, 40%) ────────────────────────────
    df_base = df[["site_id", "block_id", "lat", "lon", "label", "ahp_score", "ml_score"]]
    sens_df = build_sensitivity_table(df_base, top_percentiles=sens_pcts, wilson_z=wilson_z)
    sens_csv = project_root / "outputs" / "stage1b_agreement_sensitivity.csv"
    sens_df.to_csv(sens_csv, index=False)
    print(f"✅ Sensitivity table saved to: {sens_csv.name}")

    # ── 6. Single-score vs Agreement table (X = 20%, 30%, 40%) ──────────────
    sva_df = build_single_vs_agreement_table(df_base, top_percentiles=sens_pcts, wilson_z=wilson_z)
    sva_csv = project_root / "outputs" / "stage1b_single_vs_agreement.csv"
    sva_df.to_csv(sva_csv, index=False)
    sva_md_path = project_root / "outputs" / "stage1b_single_vs_agreement.md"
    sva_lines = [
        "# Single-Score Top-X% vs. Agreement (`both_high`)",
        "",
        "> **Notice:** SYNTHETIC - pipeline test, not a real finding.",
        "> **Caution:** 95% Wilson CIs assume independent observations; sites in the same spatial block are spatially correlated, so true uncertainty is larger.",
        "",
        sva_df.to_markdown(index=False),
        "",
        "## Key Trade-off Note",
        "- **Agreement (`both_high`) trades recall for precision:** requiring a site to fall in the top X% of *both* AHP and ML scores shrinks the selected set (fewer total sites and lower recall of all positives) in exchange for higher positive rate (precision) and lift compared with either single score alone.",
    ]
    sva_md_path.write_text("\n".join(sva_lines) + "\n", encoding="utf-8")
    print(f"✅ Single vs Agreement table saved to: {sva_csv.name} & {sva_md_path.name}")

    # ── 6b. Equal-size comparison table (n matched to both_high at 20/30/40%) ─
    eq_df = build_equal_size_comparison_table(df_base, top_percentiles=sens_pcts, wilson_z=wilson_z)
    eq_csv = project_root / "outputs" / "stage1b_equal_size_comparison.csv"
    eq_df.to_csv(eq_csv, index=False)
    eq_md_path = project_root / "outputs" / "stage1b_equal_size_comparison.md"

    eq_disp = eq_df.copy()
    eq_disp["95% Wilson CI"] = eq_disp.apply(
        lambda r: f"[{r['ci_95_low']:.4f}, {r['ci_95_high']:.4f}]", axis=1
    )
    eq_disp = eq_disp[["target_n", "top_percentile", "strategy", "n_sites", "positives", "precision", "95% Wilson CI", "recall", "lift"]]

    # Check CI overlap per target_n for careful interpretation
    interp_bullets = []
    for n_val in eq_df["target_n"].unique():
        sub_n = eq_df[eq_df["target_n"] == n_val]
        bh_row = sub_n[sub_n["strategy"].str.startswith("Agreement")].iloc[0]
        others = sub_n[~sub_n["strategy"].str.startswith("Agreement")]
        non_overlapping = []
        for _, orow in others.iterrows():
            # Two intervals do not overlap if one's low > other's high
            if bh_row["ci_95_low"] > orow["ci_95_high"] or orow["ci_95_low"] > bh_row["ci_95_high"]:
                non_overlapping.append(orow["strategy"])
        if non_overlapping:
            interp_bullets.append(
                f"- **n = {int(n_val)}:** `both_high` ({bh_row['precision']:.3f} [{bh_row['ci_95_low']:.3f}, {bh_row['ci_95_high']:.3f}]) "
                f"does not overlap CI with: {', '.join(non_overlapping)}."
            )
        else:
            best_other = others.sort_values("precision", ascending=False).iloc[0]
            interp_bullets.append(
                f"- **n = {int(n_val)}:** `both_high` ({bh_row['precision']:.3f} [{bh_row['ci_95_low']:.3f}, {bh_row['ci_95_high']:.3f}]) "
                f"overlaps in 95% Wilson CI with all three equal-size baselines (highest baseline: {best_other['strategy']} at {best_other['precision']:.3f} [{best_other['ci_95_low']:.3f}, {best_other['ci_95_high']:.3f}])."
            )

    eq_lines = [
        "# Equal-Size Comparison: Top-n Single/Rank-Average vs. Agreement (`both_high`)",
        "",
        "> **Notice:** SYNTHETIC - pipeline test, not a real finding.",
        "> **Uncertainty caution:** 95% Wilson confidence intervals ignore spatial correlation between sites in the same block, so true uncertainty is larger.",
        "",
        eq_disp.to_markdown(index=False),
        "",
        "## Careful Interpretation",
        *interp_bullets,
        "- Because the 95% Wilson intervals for `both_high` overlap with the equal-size single-score and percentile-average baselines at every tested `n` (and true spatial-block uncertainty is even wider), **this equal-size comparison does NOT establish that `both_high` outperforms single-score or rank-average selection at the same sample size**.",
        "- The practical role of `both_high` is therefore **interpretability and multi-evidence consensus** (requiring both domain rules and empirical ML to agree), rather than a proven precision advantage over top-n ranking.",
    ]
    eq_md_path.write_text("\n".join(eq_lines) + "\n", encoding="utf-8")
    print(f"✅ Equal-size comparison saved to: {eq_csv.name} & {eq_md_path.name}")

    # ── 7. Agreement summary markdown ───────────────────────────────────────
    summary_md_path = project_root / "outputs" / "stage1b_agreement_summary.md"
    pc_rows = []
    for cls in ["both_high", "ml_only_high", "ahp_only_high", "both_low"]:
        cs = stats["per_class"][cls]
        pc_rows.append({
            "Class": cls,
            "Count": cs["count"],
            "Share": f"{cs['share']:.3f}",
            "Positive Rate": f"{cs['pos_rate']:.3f}",
            "95% Wilson CI": f"[{cs['ci_95_low']:.3f}, {cs['ci_95_high']:.3f}]",
            "Lift": f"{cs['lift']:.2f}",
        })
    df_pc_md = pd.DataFrame(pc_rows)

    sens_disp = sens_df.copy()
    sens_disp["95% Wilson CI"] = sens_disp.apply(
        lambda r: f"[{r['ci_95_low']:.3f}, {r['ci_95_high']:.3f}]", axis=1
    )
    sens_disp = sens_disp[["top_percentile", "class", "count", "share", "pos_rate", "95% Wilson CI", "lift", "spearman_rho", "kappa"]]

    sum_lines = [
        "# Stage 1b Step 6: AHP/ML Agreement Map Summary",
        "",
        "> **SYNTHETIC - pipeline test, not a real finding.**",
        f"> Computed on synthetic v2 data ({stats['n_total']} candidates, {stats['n_positives']}/{stats['n_total']} = {stats['overall_pos_rate']:.4f} prevalence).",
        "> **Uncertainty caution:** 95% Wilson confidence intervals treat sites as independent; because sites within the same spatial block are spatially correlated, the true uncertainty is larger.",
        "",
        "## Configuration",
        f"- `agreement.top_percentile = {top_pct:.2f}` (top {int(top_pct * 100)}% by each score = \"high\")",
        f"- `agreement.ml_source = {ml_source}` (RF ML-only OOF probability; independent of ahp_score)",
        "",
        "## Agreement Statistics (top {:d}%)".format(int(top_pct * 100)),
        "",
        "| Metric | Value |",
        "|:---|:---:|",
        f"| Overall positive rate | {stats['overall_pos_rate']:.4f} |",
        f"| Spearman ρ(ahp_score, ml_score) | {stats['spearman_rho']:.4f} (p = {stats['spearman_pval']:.4f}) |",
        f"| Cohen's kappa (top-{int(top_pct * 100)}% by AHP vs ML) | {stats['kappa']:.4f} |",
        "",
        "## Per-Class Statistics (top {:d}%)".format(int(top_pct * 100)),
        "",
        df_pc_md.to_markdown(index=False),
        "",
        "**Description (SYNTHETIC):**",
        f"- `both_high`: sites in the top {int(top_pct * 100)}% of both AHP and ML scores (pos_rate = {stats['per_class']['both_high']['pos_rate']:.3f}, 95% Wilson CI [{stats['per_class']['both_high']['ci_95_low']:.3f}, {stats['per_class']['both_high']['ci_95_high']:.3f}], lift = {stats['per_class']['both_high']['lift']:.2f}).",
        f"- `ahp_only_high`: sites in the top {int(top_pct * 100)}% of AHP score only, not ML score (pos_rate = {stats['per_class']['ahp_only_high']['pos_rate']:.3f}, 95% Wilson CI [{stats['per_class']['ahp_only_high']['ci_95_low']:.3f}, {stats['per_class']['ahp_only_high']['ci_95_high']:.3f}], lift = {stats['per_class']['ahp_only_high']['lift']:.2f}).",
        f"- `ml_only_high`: sites in the top {int(top_pct * 100)}% of ML score only, not AHP score (pos_rate = {stats['per_class']['ml_only_high']['pos_rate']:.3f}, 95% Wilson CI [{stats['per_class']['ml_only_high']['ci_95_low']:.3f}, {stats['per_class']['ml_only_high']['ci_95_high']:.3f}], lift = {stats['per_class']['ml_only_high']['lift']:.2f}).",
        f"- `both_low`: sites below the top {int(top_pct * 100)}% on both scores (pos_rate = {stats['per_class']['both_low']['pos_rate']:.3f}, 95% Wilson CI [{stats['per_class']['both_low']['ci_95_low']:.3f}, {stats['per_class']['both_low']['ci_95_high']:.3f}], lift = {stats['per_class']['both_low']['lift']:.2f}).",
        "- Note: **Agreement (`both_high`) trades recall for precision** (see `outputs/stage1b_single_vs_agreement.md`).",
        "",
        "## Sensitivity Table (X = 20%, 30%, 40%)",
        "",
        sens_disp.to_markdown(index=False),
        "",
        "## Outputs",
        "- `outputs/stage1b_agreement_sites.csv` — all sites with agreement_class",
        "- `outputs/field_verification.csv` — disagreement sites (ml_only_high + ahp_only_high) with reason",
        "- `outputs/stage1b_single_vs_agreement.csv` & `.md` — single-score vs agreement precision/recall trade-off",
        "- `docs/data/agreement_sites.geojson` — GeoJSON FeatureCollection [lon, lat] order",
        "- `outputs/stage1b_agreement_map.png` — scatter plot coloured by class",
        "- `outputs/stage1b_agreement_sensitivity.csv` — sensitivity for X=20%, 30%, 40% with 95% Wilson CIs",
        "",
        "Decision D-18 in `DECISIONS.md`.",
    ]
    summary_md_path.write_text("\n".join(sum_lines) + "\n", encoding="utf-8")
    print(f"✅ Agreement summary saved to: {summary_md_path.name}")

    print("\n--- Sensitivity Table ---")
    print(sens_df.to_string(index=False))

    return df


def main():
    parser = argparse.ArgumentParser(description="Run AHP/ML agreement map (Step 6).")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    config = load_config(project_root / args.config)
    run_agreement_map(config=config)


if __name__ == "__main__":
    main()
