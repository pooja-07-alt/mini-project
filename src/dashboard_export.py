"""
dashboard_export.py
───────────────────
Stage 1b Step 8: Export pipeline outputs to docs/data/ and docs/img/
for the static Leaflet dashboard (docs/index.html).

Outputs:
  - docs/data/agreement_sites.geojson  ([lon, lat] order)
  - docs/data/ranked_sites.geojson     ([lon, lat] order, includes obj_*_good & robust)
  - docs/data/summary.json             (counts, comparison, single_vs_agreement, equal_size, scenario)
  - docs/img/stage1b_roc_pr_curves.png
  - docs/img/stage1b_optimization_tradeoffs.png

SYNTHETIC - pipeline test, not a real finding.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yaml

from src.agreement import build_geojson as build_agreement_geojson
from src.optimization import build_ranked_geojson

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"


def load_config(config_path: Optional[str | Path] = None) -> dict:
    """Load configuration dictionary from YAML file."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _df_to_records(df: pd.DataFrame) -> list[dict]:
    """Convert DataFrame to JSON-safe list of dicts (no NaN/Inf)."""
    records = []
    for _, row in df.iterrows():
        rec = {}
        for col in df.columns:
            val = row[col]
            if isinstance(val, (np.integer,)):
                val = int(val)
            elif isinstance(val, (np.floating, float)):
                val = None if (np.isnan(val) or np.isinf(val)) else float(val)
            elif isinstance(val, (np.bool_, bool)):
                val = bool(val)
            rec[col] = val
        records.append(rec)
    return records


def export_dashboard_data(config: Optional[dict] = None) -> dict:
    """
    Read real pipeline CSVs from outputs/ and export:
      - docs/data/agreement_sites.geojson
      - docs/data/ranked_sites.geojson
      - docs/data/summary.json
      - docs/img/stage1b_roc_pr_curves.png
      - docs/img/stage1b_optimization_tradeoffs.png
    """
    if config is None:
        config = load_config()

    root = Path(__file__).resolve().parent.parent
    docs_data = root / "docs" / "data"
    docs_img = root / "docs" / "img"
    docs_data.mkdir(parents=True, exist_ok=True)
    docs_img.mkdir(parents=True, exist_ok=True)

    # 1. GeoJSONs from CSVs
    df_agree = pd.read_csv(root / config["paths"]["agreement_sites_csv"])
    agree_gj = build_agreement_geojson(df_agree)
    agree_gj_path = docs_data / "agreement_sites.geojson"
    agree_gj_path.write_text(json.dumps(agree_gj, indent=2), encoding="utf-8")

    df_ranked = pd.read_csv(root / config["paths"]["ranked_sites_csv"])
    ranked_gj = build_ranked_geojson(df_ranked)
    ranked_gj_path = docs_data / "ranked_sites.geojson"
    ranked_gj_path.write_text(json.dumps(ranked_gj, indent=2), encoding="utf-8")

    # 1b. Variants JSON for live height-dependent dashboard re-ranking (Step 8b)
    variants_csv_path = root / "outputs" / "stage1b_variants.csv"
    df_variants = pd.read_csv(variants_csv_path)
    variant_cols = [
        "site_id", "lat", "lon", "height_m", "effective_storage_m3",
        "cost_proxy", "submerged_ha", "obj_storage_good", "obj_cost_good",
        "obj_submerged_good", "pareto_front", "agreement_class",
        "ahp_score", "ml_prob", "robust",
    ]
    variants_records = _df_to_records(df_variants[variant_cols])
    variants_json_path = docs_data / "variants.json"
    variants_json_path.write_text(json.dumps(variants_records), encoding="utf-8")

    # 2. Summary JSON copied strictly from outputs/*.csv
    df_comp = pd.read_csv(root / config["paths"]["comparison_table_csv"])
    df_sva = pd.read_csv(root / "outputs" / "stage1b_single_vs_agreement.csv")
    df_eq = pd.read_csv(root / "outputs" / "stage1b_equal_size_comparison.csv")
    df_scen = pd.read_csv(root / config["paths"]["scenario_comparison_csv"])
    df_rsens = pd.read_csv(root / config["paths"]["rank_sensitivity_csv"])

    counts_per_class = {
        str(k): int(v)
        for k, v in df_agree["agreement_class"].value_counts().items()
    }

    summary = {
        "notice": "SYNTHETIC - pipeline test, not a real finding.",
        "total_candidates": int(len(df_agree)),
        "ranked_sites_count": int(len(df_ranked)),
        "pareto_front1_count": int((df_ranked["pareto_front"] == 1).sum()),
        "robust_sites_count": int(df_ranked["robust"].sum()),
        "counts_per_class": counts_per_class,
        "weight_presets": config["optimization"]["weight_presets"],
        "comparison_table": _df_to_records(df_comp),
        "single_vs_agreement_table": _df_to_records(df_sva),
        "equal_size_table": _df_to_records(df_eq),
        "scenario_table": _df_to_records(df_scen),
        "rank_sensitivity_table": _df_to_records(df_rsens),
    }

    summary_path = docs_data / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # 3. Copy plots to docs/img/
    roc_src = root / config["paths"]["roc_pr_plot_png"]
    trade_src = root / config["paths"]["tradeoff_plot_png"]
    for src_img in [roc_src, trade_src]:
        if src_img.exists():
            shutil.copy2(src_img, docs_img / src_img.name)

    print(f"✅ Exported {len(df_agree)} agreement sites -> {agree_gj_path.relative_to(root)}")
    print(f"✅ Exported {len(df_ranked)} ranked sites -> {ranked_gj_path.relative_to(root)}")
    print(f"✅ Exported {len(variants_records)} variants -> {variants_json_path.relative_to(root)}")
    print(f"✅ Exported summary -> {summary_path.relative_to(root)}")
    print(f"✅ Copied plots -> docs/img/")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Export dashboard GeoJSON, summary.json, and plots.")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    args = parser.parse_args()
    cfg = load_config(Path(__file__).resolve().parent.parent / args.config)
    export_dashboard_data(config=cfg)


if __name__ == "__main__":
    main()
