"""
optimization.py
───────────────
Stage 1b Step 7: Multi-Objective Site & Dam-Height Ranking.

Evaluates each candidate site (from Agreement Map class `both_high` by default)
across a discrete grid of dam heights (config: optimization.height_grid_m).
Each (site, height) pair is one design variant.

Three objectives per variant (all parameters in config.yaml):
  1. effective_storage_m3 (maximize) : reservoir wedge geometry capped by
     SCS Curve Number runoff_volume_m3 * capture_fraction (via src/hydrology.py).
  2. cost_proxy (minimize, unitless) : scales with dam wall length (valley_width_m),
     height, slope_deg, and dist_to_road_m. Never called "cost".
  3. submerged_ha (minimize)         : reservoir surface area * cropland_fraction_upstream.

Two ranking approaches:
  (a) Min-max normalized weighted scores under 3 presets: balanced, water_first, low_cost.
  (b) Exact Pareto non-dominated sorting (pymoo NonDominatedSorting) across all variants.

Site-level selection:
  For each site, keep the variant with the lowest (best) pareto_front,
  breaking ties by highest balanced weighted score.

SYNTHETIC - pipeline test, not a real finding.
"""

from __future__ import annotations

import argparse
import json
import math
import warnings
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

from src.hydrology import compute_runoff_volume_m3

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"


def load_config(config_path: Optional[str | Path] = None) -> dict:
    """Load configuration dictionary from YAML file."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def compute_variant_objectives(
    site_row: pd.Series | dict,
    height_m: float,
    config: Optional[dict] = None,
) -> dict:
    """
    Compute the three objectives for a single (site, dam_height_m) design variant.

    Formulas (documented in ARCHITECTURE.md):
      1. Geometry:
         slope_eff = max(slope_deg, min_slope_deg_for_geom)
         pool_length_m = h / tan(radians(slope_eff))
         avg_width_m = 0.5 * (stream_width_m + valley_width_m)
         reservoir_area_m2 = avg_width_m * pool_length_m
         storage_m3 = 0.5 * reservoir_area_m2 * h * storage_efficiency_factor
         effective_storage_m3 = min(storage_m3, runoff_cap_m3) if use_runoff_cap else storage_m3
      2. Cost proxy (unitless):
         cost_proxy = (valley_width_m * h) * (1 + c_slope * slope_deg) * (1 + c_road * dist_to_road_m)
      3. Submerged cropland (ha):
         submerged_ha = (reservoir_area_m2 * cropland_fraction_upstream) / 10000.0
    """
    if config is None:
        config = load_config()
    opt = config.get("optimization", {})

    min_slope = float(opt.get("min_slope_deg_for_geom", 0.5))
    eff_factor = float(opt.get("storage_efficiency_factor", 0.60))
    use_cap = bool(opt.get("use_runoff_cap", True))
    capture_frac = float(opt.get("capture_fraction", 0.25))
    c_slope = float(opt.get("cost_slope_coeff", 0.05))
    c_road = float(opt.get("cost_road_coeff", 0.0005))

    # Extract site attributes with safe fallbacks if a column is missing
    slope_deg = float(site_row.get("slope_deg", 5.0))
    valley_w = float(site_row.get("valley_width_m", 40.0))
    stream_w = float(site_row.get("stream_width_m", min(10.0, valley_w * 0.25)))
    dist_road = float(site_row.get("dist_to_road_m", 500.0))
    crop_frac = float(site_row.get("cropland_fraction_upstream", 0.30))
    rainfall_mm = float(site_row.get("rainfall_mm", 750.0))
    catchment_km2 = float(site_row.get("catchment_area_km2", 2.0))
    soil_texture = str(site_row.get("soil_texture", "loamy"))
    lulc_class = str(site_row.get("lulc_class", "cropland"))

    h = float(height_m)
    slope_eff = max(slope_deg, min_slope)
    tan_beta = math.tan(math.radians(slope_eff))

    # Backwater pool length and reservoir surface area
    pool_length_m = h / tan_beta
    avg_width_m = 0.5 * (stream_w + valley_w)
    reservoir_area_m2 = avg_width_m * pool_length_m

    # Geometric storage (wedge volume * efficiency factor)
    storage_m3 = 0.5 * reservoir_area_m2 * h * eff_factor

    # SCS Curve Number runoff cap
    runoff_mm, runoff_vol_m3 = compute_runoff_volume_m3(
        rainfall_mm=rainfall_mm,
        catchment_area_km2=catchment_km2,
        soil_texture=soil_texture,
        lulc_class=lulc_class,
        config=config,
    )
    runoff_cap_m3 = runoff_vol_m3 * capture_frac
    effective_storage_m3 = min(storage_m3, runoff_cap_m3) if use_cap else storage_m3

    # Unitless cost proxy (never called "cost")
    cost_proxy = (valley_w * h) * (1.0 + c_slope * slope_deg) * (1.0 + c_road * dist_road)

    # Submerged cropland area in hectares
    submerged_ha = (reservoir_area_m2 * crop_frac) / 10_000.0

    return {
        "storage_m3": float(storage_m3),
        "runoff_cap_m3": float(runoff_cap_m3),
        "effective_storage_m3": float(effective_storage_m3),
        "cost_proxy": float(cost_proxy),
        "submerged_ha": float(submerged_ha),
    }


def assign_pareto_fronts(
    df_variants: pd.DataFrame,
    storage_col: str = "effective_storage_m3",
    cost_col: str = "cost_proxy",
    submerged_col: str = "submerged_ha",
) -> np.ndarray:
    """
    Assign 1-indexed Pareto front numbers using pymoo NonDominatedSorting.
    Maximizes storage_col, minimizes cost_col and submerged_col.
    """
    F = np.column_stack([
        -df_variants[storage_col].values.astype(float),
        df_variants[cost_col].values.astype(float),
        df_variants[submerged_col].values.astype(float),
    ])
    fronts = NonDominatedSorting().do(F)
    front_nums = np.zeros(len(df_variants), dtype=int)
    for front_idx, member_indices in enumerate(fronts, start=1):
        front_nums[member_indices] = front_idx
    return front_nums


def _minmax_norm(arr: np.ndarray) -> np.ndarray:
    """Min-max normalize array to [0, 1], returning 0.5 if constant."""
    lo = float(np.min(arr))
    hi = float(np.max(arr))
    if hi - lo <= 1e-12:
        return np.full_like(arr, 0.5, dtype=float)
    return (arr - lo) / (hi - lo)


def add_weighted_scores(df_variants: pd.DataFrame, config: dict) -> pd.DataFrame:
    """
    Min-max normalize objectives across all variants and compute weighted scores
    for each preset in config.optimization.weight_presets.
    Stores obj_storage_good, obj_cost_good, obj_submerged_good in [0, 1] where 1 is always best.
    Higher weighted score = better.
    """
    df_out = df_variants.copy()
    norm_storage = _minmax_norm(df_out["effective_storage_m3"].values)
    norm_cost_benefit = 1.0 - _minmax_norm(df_out["cost_proxy"].values)
    norm_sub_benefit = 1.0 - _minmax_norm(df_out["submerged_ha"].values)

    df_out["obj_storage_good"] = np.round(norm_storage, 6)
    df_out["obj_cost_good"] = np.round(norm_cost_benefit, 6)
    df_out["obj_submerged_good"] = np.round(norm_sub_benefit, 6)

    presets = config["optimization"]["weight_presets"]
    for preset_name, w in presets.items():
        score = (
            float(w["storage"]) * norm_storage
            + float(w["cost_proxy"]) * norm_cost_benefit
            + float(w["submerged_ha"]) * norm_sub_benefit
        )
        df_out[f"score_{preset_name}"] = np.round(score, 4)

    return df_out


def build_ranked_geojson(df_sites: pd.DataFrame) -> dict:
    """Build GeoJSON FeatureCollection with [lon, lat] coordinate order."""
    features = []
    for _, row in df_sites.iterrows():
        features.append({
            "type": "Feature",
            "geometry": {
                "type": "Point",
                "coordinates": [round(float(row["lon"]), 5), round(float(row["lat"]), 5)],
            },
            "properties": {
                "site_id": int(row["site_id"]),
                "ahp_score": round(float(row["ahp_score"]), 3),
                "ml_prob": round(float(row["ml_prob"]), 4),
                "agreement_class": str(row["agreement_class"]),
                "best_height_m": float(row["best_height_m"]),
                "effective_storage_m3": round(float(row["effective_storage_m3"]), 2),
                "cost_proxy": round(float(row["cost_proxy"]), 2),
                "submerged_ha": round(float(row["submerged_ha"]), 4),
                "obj_storage_good": float(row["obj_storage_good"]),
                "obj_cost_good": float(row["obj_cost_good"]),
                "obj_submerged_good": float(row["obj_submerged_good"]),
                "score_balanced": float(row["score_balanced"]),
                "score_water_first": float(row["score_water_first"]),
                "score_low_cost": float(row["score_low_cost"]),
                "pareto_front": int(row["pareto_front"]),
                "n_presets_top10": int(row["n_presets_top10"]),
                "robust": bool(row["robust"]),
            },
        })
    return {
        "type": "FeatureCollection",
        "features": features,
        "metadata": {
            "note": "SYNTHETIC - pipeline test, not a real finding.",
            "coordinate_order": "[lon, lat] per GeoJSON spec (RFC 7946)",
            "bbox": [75.05, 15.10, 75.60, 15.65],
        },
    }


def plot_tradeoffs(df_sites: pd.DataFrame, save_path: Path):
    """
    Plot effective_storage_m3 vs cost_proxy, coloured by submerged_ha,
    with Pareto front 1 sites highlighted.
    """
    fig, ax = plt.subplots(figsize=(10, 6.5))

    non_f1 = df_sites[df_sites["pareto_front"] > 1]
    f1 = df_sites[df_sites["pareto_front"] == 1]

    sc = ax.scatter(
        non_f1["cost_proxy"],
        non_f1["effective_storage_m3"],
        c=non_f1["submerged_ha"],
        cmap="viridis",
        alpha=0.65,
        s=45,
        label=f"Front > 1 (n={len(non_f1)})",
    )
    ax.scatter(
        f1["cost_proxy"],
        f1["effective_storage_m3"],
        c=f1["submerged_ha"],
        cmap="viridis",
        edgecolors="red",
        linewidths=1.8,
        s=95,
        marker="D",
        label=f"Pareto Front 1 (n={len(f1)})",
    )
    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label("Submerged Cropland (ha)", fontsize=10)

    ax.set_title(
        "Check Dam Optimization Trade-offs (Effective Storage vs Cost Proxy)\n"
        "[SYNTHETIC - pipeline test, not a real finding]",
        fontsize=11,
    )
    ax.set_xlabel("Cost Proxy (unitless)", fontsize=10)
    ax.set_ylabel("Effective Storage (m3)", fontsize=10)
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()

    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✅ Trade-off plot saved to: {save_path.name}")


def run_optimization_ranking(config: Optional[dict] = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Execute Step 7 optimization ranking pipeline.
    Returns (df_ranked_sites, df_variants).
    """
    if config is None:
        config = load_config()

    project_root = Path(__file__).resolve().parent.parent
    opt_cfg = config["optimization"]

    print("=" * 65)
    print("STAGE 1b - STEP 7: MULTI-OBJECTIVE OPTIMIZATION RANKING")
    print("=" * 65)

    # 1. Load agreement sites & full candidate attributes
    agree_path = project_root / config["paths"]["agreement_sites_csv"]
    cand_path = project_root / config["paths"]["candidates_ahp_csv"]
    df_agree = pd.read_csv(agree_path)
    df_cand = pd.read_csv(cand_path)

    # Merge physical attributes onto agreement table
    merge_cols = [
        c for c in df_cand.columns
        if c not in {"block_id", "lat", "lon", "label", "ahp_score"}
    ]
    df_all = df_agree.merge(df_cand[merge_cols], on="site_id", how="left")

    # Filter to included classes (default: ["both_high"])
    include_classes = list(opt_cfg.get("include_classes", ["both_high"]))
    min_sites = int(opt_cfg.get("min_sites_for_ranking", 15))
    df_selected = df_all[df_all["agreement_class"].isin(include_classes)].copy()
    df_selected["expanded_from_disagreement"] = False

    if len(df_selected) < min_sites:
        warnings.warn(
            f"Only {len(df_selected)} sites in {include_classes} (< {min_sites}); "
            "adding ml_only_high and ahp_only_high sites."
        )
        df_extra = df_all[df_all["agreement_class"].isin(["ml_only_high", "ahp_only_high"])].copy()
        df_extra["expanded_from_disagreement"] = True
        df_selected = pd.concat([df_selected, df_extra], ignore_index=True)

    print(f"Selected {len(df_selected)} sites (classes={include_classes}, min_sites={min_sites}).")

    # 2. Build (site, height) variants
    height_grid = [float(h) for h in opt_cfg.get("height_grid_m", [1.5, 2.0, 2.5, 3.0, 3.5, 4.0])]
    variant_rows = []
    for _, row in df_selected.iterrows():
        for h in height_grid:
            objs = compute_variant_objectives(row, h, config=config)
            variant_rows.append({
                "site_id": int(row["site_id"]),
                "lat": float(row["lat"]),
                "lon": float(row["lon"]),
                "ahp_score": float(row["ahp_score"]),
                "ml_prob": float(row["ml_score"]),
                "agreement_class": str(row["agreement_class"]),
                "expanded_from_disagreement": bool(row["expanded_from_disagreement"]),
                "height_m": h,
                **objs,
            })

    df_variants = pd.DataFrame(variant_rows)
    assert not df_variants[["effective_storage_m3", "cost_proxy", "submerged_ha"]].isna().any().any()

    # 3. Weighted scores + Pareto fronts across ALL variants
    df_variants = add_weighted_scores(df_variants, config)
    df_variants["pareto_front"] = assign_pareto_fronts(df_variants)

    print(f"Total (site, height) variants: {len(df_variants)}")
    print(f"Pareto Front-1 variants: {int((df_variants['pareto_front'] == 1).sum())}")

    # 3b. Per-preset site-level rankings using EACH preset's own best variant per site (Step 8b)
    k = int(opt_cfg.get("top_k_sensitivity", 10))
    preset_rankings = {}
    preset_top10 = {}
    for pname in ["balanced", "water_first", "low_cost"]:
        pcol = f"score_{pname}"
        df_p = (
            df_variants.sort_values(
                by=[pcol, "effective_storage_m3", "site_id"],
                ascending=[False, False, True],
            )
            .drop_duplicates(subset=["site_id"], keep="first")
            .sort_values(by=[pcol, "effective_storage_m3", "site_id"], ascending=[False, False, True])
            .reset_index(drop=True)
        )
        preset_rankings[pname] = df_p
        preset_top10[pname] = set(df_p.head(k)["site_id"])

    # 4. Keep best variant per site for Pareto summary: lowest pareto_front, ties broken by score_balanced
    df_sorted = df_variants.sort_values(
        by=["pareto_front", "score_balanced", "effective_storage_m3"],
        ascending=[True, False, False],
    )
    df_sites = df_sorted.drop_duplicates(subset=["site_id"], keep="first").copy()
    df_sites = df_sites.rename(columns={"height_m": "best_height_m"})
    df_sites = df_sites.sort_values(
        by=["pareto_front", "score_balanced"],
        ascending=[True, False],
    ).reset_index(drop=True)

    # Compute n_presets_top10 and robust flag using each preset's own best variant per site
    df_sites["n_presets_top10"] = df_sites["site_id"].apply(
        lambda sid: sum(int(sid in preset_top10[p]) for p in ["balanced", "water_first", "low_cost"])
    )
    df_sites["robust"] = (df_sites["pareto_front"] == 1) & (df_sites["n_presets_top10"] >= 2)

    # Attach site-level robust flag to all variants and save stage1b_variants.csv
    robust_map = dict(zip(df_sites["site_id"], df_sites["robust"]))
    df_variants["robust"] = df_variants["site_id"].map(robust_map).fillna(False).astype(bool)
    variants_csv = project_root / "outputs" / "stage1b_variants.csv"
    df_variants.to_csv(variants_csv, index=False)
    print(f"✅ All variants saved to: {variants_csv.name} (n={len(df_variants)})")

    # Order columns cleanly
    site_cols = [
        "site_id", "lat", "lon", "ahp_score", "ml_prob", "agreement_class",
        "best_height_m", "effective_storage_m3", "cost_proxy", "submerged_ha",
        "obj_storage_good", "obj_cost_good", "obj_submerged_good",
        "score_balanced", "score_water_first", "score_low_cost", "pareto_front",
        "n_presets_top10", "robust",
        "expanded_from_disagreement", "storage_m3", "runoff_cap_m3",
    ]
    df_sites = df_sites[site_cols]

    n_front1_sites = int((df_sites["pareto_front"] == 1).sum())
    n_robust_sites = int(df_sites["robust"].sum())
    print(f"Pareto Front-1 sites (site-level): {n_front1_sites} / {len(df_sites)}")
    print(f"Robust sites (Front-1 & >=2 presets top-10): {n_robust_sites}")

    # 5. Save stage1b_ranked_sites.csv & stage1b_robust_sites.csv
    ranked_csv = project_root / config["paths"].get("ranked_sites_csv", "outputs/stage1b_ranked_sites.csv")
    ranked_csv.parent.mkdir(parents=True, exist_ok=True)
    df_sites.to_csv(ranked_csv, index=False)
    print(f"✅ Ranked sites saved to: {ranked_csv.name}")

    robust_csv = project_root / "outputs" / "stage1b_robust_sites.csv"
    df_robust = df_sites[df_sites["robust"]].sort_values(
        by=["n_presets_top10", "score_balanced"], ascending=[False, False]
    )
    df_robust.to_csv(robust_csv, index=False)
    print(f"✅ Robust sites saved to: {robust_csv.name} (n={len(df_robust)})")

    # 6. Top-15 table
    top_n = int(opt_cfg.get("top_n_export", 15))
    df_top15 = df_sites.head(top_n).copy()
    top15_csv = project_root / config["paths"].get("optimization_top15_csv", "outputs/stage1b_top15_ranked_sites.csv")
    df_top15.to_csv(top15_csv, index=False)
    top15_md = top15_csv.with_suffix(".md")
    top15_md.write_text(
        "# Top-15 Ranked Check Dam Sites\n\n"
        "> **SYNTHETIC - pipeline test, not a real finding.**\n\n"
        + df_top15[[
            "site_id", "best_height_m", "effective_storage_m3", "cost_proxy",
            "submerged_ha", "score_balanced", "score_water_first", "score_low_cost", "pareto_front"
        ]].to_markdown(index=False) + "\n",
        encoding="utf-8",
    )
    print(f"✅ Top-{top_n} table saved to: {top15_csv.name} & {top15_md.name}")

    # 7. Rank-sensitivity table: overlap of top-K under 3 presets (each using its own best variant) and Pareto Front 1
    top_sets = {
        "balanced": preset_top10["balanced"],
        "water_first": preset_top10["water_first"],
        "low_cost": preset_top10["low_cost"],
        "pareto_front_1": set(df_sites[df_sites["pareto_front"] == 1]["site_id"]),
    }
    sens_rows = []
    keys = list(top_sets.keys())
    for a in keys:
        row_dict = {"ranking": a, "set_size": len(top_sets[a])}
        for b in keys:
            row_dict[f"overlap_with_{b}"] = len(top_sets[a].intersection(top_sets[b]))
        sens_rows.append(row_dict)
    df_sens = pd.DataFrame(sens_rows)
    sens_csv = project_root / config["paths"].get("rank_sensitivity_csv", "outputs/stage1b_rank_sensitivity.csv")
    df_sens.to_csv(sens_csv, index=False)
    sens_csv.with_suffix(".md").write_text(
        f"# Rank Sensitivity Table (Top-{k} Preset Overlap & Pareto Front 1)\n\n"
        "> **SYNTHETIC - pipeline test, not a real finding.**\n\n"
        + df_sens.to_markdown(index=False) + "\n",
        encoding="utf-8",
    )
    print(f"✅ Rank-sensitivity table saved to: {sens_csv.name}")

    # 8. Trade-off plot & best_height_m histogram (Step 7c)
    plot_path = project_root / config["paths"].get("tradeoff_plot_png", "outputs/stage1b_optimization_tradeoffs.png")
    plot_tradeoffs(df_sites, plot_path)

    hist_path = project_root / "outputs" / "stage1b_best_height_histogram.png"
    counts = df_sites["best_height_m"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.bar([str(h) for h in counts.index], counts.values, color="#2d6ef0", edgecolor="#e6edf3")
    for idx, val in enumerate(counts.values):
        ax.text(idx, val + 0.8, str(val), ha="center", va="bottom", fontsize=9)
    ax.set_title(
        "Distribution of Selected Dam Heights (best_height_m)\n"
        "[SYNTHETIC - pipeline test, not a real finding]",
        fontsize=11,
    )
    ax.set_xlabel("Best Dam Height (m)", fontsize=10)
    ax.set_ylabel("Number of Sites", fontsize=10)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(hist_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✅ Best-height histogram saved to: {hist_path.name}")

    # 9. GeoJSON
    gj_path = project_root / config["paths"].get("ranked_docs_geojson", "docs/data/ranked_sites.geojson")
    gj_path.parent.mkdir(parents=True, exist_ok=True)
    with open(gj_path, "w", encoding="utf-8") as f:
        json.dump(build_ranked_geojson(df_sites), f, indent=2)
    print(f"✅ GeoJSON saved to: docs/data/ranked_sites.geojson")

    return df_sites, df_variants


def run_nsga2_validation(
    df_variants: pd.DataFrame,
    config: Optional[dict] = None,
) -> pd.DataFrame:
    """
    Step 7b: Run pymoo NSGA-II over the discrete (site_index, height_index) space
    and measure how many exact brute-force Front-1 variants it recovers across
    different population sizes and generation counts (from config.yaml).
    """
    from pymoo.core.problem import ElementwiseProblem
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.operators.sampling.rnd import IntegerRandomSampling
    from pymoo.operators.crossover.sbx import SBX
    from pymoo.operators.mutation.pm import PM
    from pymoo.operators.repair.rounding import RoundingRepair
    from pymoo.optimize import minimize

    if config is None:
        config = load_config()
    project_root = Path(__file__).resolve().parent.parent
    nsga_cfg = config["optimization"].get("nsga2", {})
    pop_sizes = [int(p) for p in nsga_cfg.get("pop_sizes", [50, 100])]
    n_gens_list = [int(g) for g in nsga_cfg.get("n_gens_list", [40, 80])]
    seed = int(nsga_cfg.get("seed", 42))

    site_ids = sorted(df_variants["site_id"].unique())
    heights = sorted(df_variants["height_m"].unique())
    lookup = {
        (int(r["site_id"]), float(r["height_m"])): (
            -float(r["effective_storage_m3"]),
            float(r["cost_proxy"]),
            float(r["submerged_ha"]),
        )
        for _, r in df_variants.iterrows()
    }
    exact_front1 = {
        (int(r["site_id"]), float(r["height_m"]))
        for _, r in df_variants[df_variants["pareto_front"] == 1].iterrows()
    }

    class VariantProblem(ElementwiseProblem):
        def __init__(self):
            super().__init__(
                n_var=2,
                n_obj=3,
                xl=np.array([0, 0]),
                xu=np.array([len(site_ids) - 1, len(heights) - 1]),
                vtype=int,
            )

        def _evaluate(self, x, out, *args, **kwargs):
            sid = site_ids[int(round(x[0]))]
            h = heights[int(round(x[1]))]
            out["F"] = np.array(lookup[(sid, h)], dtype=float)

    rows = []
    print("\n" + "=" * 65)
    print("STAGE 1b - STEP 7b: NSGA-II VALIDATION VS EXACT PARETO FRONT-1")
    print("=" * 65)

    for pop_size in pop_sizes:
        for n_gen in n_gens_list:
            alg = NSGA2(
                pop_size=pop_size,
                sampling=IntegerRandomSampling(),
                crossover=SBX(prob=0.9, eta=15, vtype=float, repair=RoundingRepair()),
                mutation=PM(eta=20, vtype=float, repair=RoundingRepair()),
                eliminate_duplicates=True,
            )
            res = minimize(
                VariantProblem(),
                alg,
                ("n_gen", n_gen),
                seed=seed,
                verbose=False,
            )
            found = {
                (site_ids[int(round(x[0]))], heights[int(round(x[1]))])
                for x in np.atleast_2d(res.X)
            }
            recovered = len(found.intersection(exact_front1))
            pct = (recovered / len(exact_front1)) * 100.0 if exact_front1 else 0.0
            rows.append({
                "pop_size": pop_size,
                "n_gen": n_gen,
                "exact_front1_count": len(exact_front1),
                "nsga2_unique_solutions": len(found),
                "exact_front1_recovered": recovered,
                "recovery_pct": round(pct, 2),
            })
            print(f"  pop={pop_size:3d}, gen={n_gen:3d}: recovered {recovered}/{len(exact_front1)} ({pct:.1f}%) exact Front-1 variants")

    df_nsga = pd.DataFrame(rows)
    out_csv = project_root / config["paths"].get("nsga2_comparison_csv", "outputs/stage1b_nsga2_validation.csv")
    df_nsga.to_csv(out_csv, index=False)
    print(f"✅ NSGA-II validation saved to: {out_csv.name}")
    return df_nsga


def main():
    parser = argparse.ArgumentParser(description="Run Step 7 multi-objective optimization ranking.")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--run-nsga2", action="store_true", help="Also run Step 7b NSGA-II validation.")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    config = load_config(project_root / args.config)
    _, df_variants = run_optimization_ranking(config=config)
    if args.run_nsga2:
        run_nsga2_validation(df_variants, config=config)


if __name__ == "__main__":
    main()
