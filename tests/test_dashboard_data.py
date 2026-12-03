"""
test_dashboard_data.py
──────────────────────
Tests for Step 8 Dashboard data exports in docs/data/:
  - agreement_sites.geojson: required properties, finite numbers, [lon, lat] inside bbox
  - ranked_sites.geojson: required properties, finite numbers, [lon, lat] inside bbox
  - summary.json: counts and tables match the source CSVs in outputs/
"""

import json
import math
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCS_DATA = PROJECT_ROOT / "docs" / "data"

LON_MIN, LON_MAX = 75.05, 75.60
LAT_MIN, LAT_MAX = 15.10, 15.65


def _assert_finite(val, name: str):
    assert val is not None, f"{name} is None"
    assert isinstance(val, (int, float)), f"{name} not numeric: {type(val)}"
    assert math.isfinite(val), f"{name} not finite: {val}"


def test_agreement_geojson_valid():
    path = DOCS_DATA / "agreement_sites.geojson"
    assert path.exists(), "docs/data/agreement_sites.geojson missing"
    gj = json.loads(path.read_text(encoding="utf-8"))
    assert gj["type"] == "FeatureCollection"
    assert len(gj["features"]) == 563

    req_props = {"site_id", "block_id", "ahp_score", "ml_score", "agreement_class", "label"}
    for feat in gj["features"]:
        lon, lat = feat["geometry"]["coordinates"]
        _assert_finite(lon, "lon")
        _assert_finite(lat, "lat")
        assert LON_MIN <= lon <= LON_MAX
        assert LAT_MIN <= lat <= LAT_MAX

        props = feat["properties"]
        assert req_props.issubset(props.keys())
        _assert_finite(props["ahp_score"], "ahp_score")
        _assert_finite(props["ml_score"], "ml_score")


def test_ranked_geojson_valid():
    path = DOCS_DATA / "ranked_sites.geojson"
    assert path.exists(), "docs/data/ranked_sites.geojson missing"
    gj = json.loads(path.read_text(encoding="utf-8"))
    assert gj["type"] == "FeatureCollection"
    assert len(gj["features"]) > 0

    req_props = {
        "site_id", "ahp_score", "ml_prob", "agreement_class", "best_height_m",
        "effective_storage_m3", "cost_proxy", "submerged_ha",
        "obj_storage_good", "obj_cost_good", "obj_submerged_good",
        "score_balanced", "score_water_first", "score_low_cost",
        "pareto_front", "n_presets_top10", "robust",
    }
    for feat in gj["features"]:
        lon, lat = feat["geometry"]["coordinates"]
        _assert_finite(lon, "lon")
        _assert_finite(lat, "lat")
        assert LON_MIN <= lon <= LON_MAX
        assert LAT_MIN <= lat <= LAT_MAX

        props = feat["properties"]
        assert req_props.issubset(props.keys())
        for num_k in [
            "ahp_score", "ml_prob", "best_height_m",
            "effective_storage_m3", "cost_proxy", "submerged_ha",
            "obj_storage_good", "obj_cost_good", "obj_submerged_good",
            "score_balanced", "score_water_first", "score_low_cost",
        ]:
            _assert_finite(props[num_k], num_k)


def test_summary_json_matches_source_csvs():
    sum_path = DOCS_DATA / "summary.json"
    assert sum_path.exists(), "docs/data/summary.json missing"
    summary = json.loads(sum_path.read_text(encoding="utf-8"))

    df_agree = pd.read_csv(PROJECT_ROOT / "outputs" / "stage1b_agreement_sites.csv")
    df_ranked = pd.read_csv(PROJECT_ROOT / "outputs" / "stage1b_ranked_sites.csv")
    df_comp = pd.read_csv(PROJECT_ROOT / "outputs" / "stage1b_comparison_table.csv")
    df_sva = pd.read_csv(PROJECT_ROOT / "outputs" / "stage1b_single_vs_agreement.csv")
    df_eq = pd.read_csv(PROJECT_ROOT / "outputs" / "stage1b_equal_size_comparison.csv")
    df_scen = pd.read_csv(PROJECT_ROOT / "outputs" / "stage1b_scenario_comparison.csv")

    assert summary["total_candidates"] == len(df_agree)
    assert summary["ranked_sites_count"] == len(df_ranked)
    assert summary["pareto_front1_count"] == int((df_ranked["pareto_front"] == 1).sum())
    assert summary["robust_sites_count"] == int(df_ranked["robust"].sum())

    expected_counts = {str(k): int(v) for k, v in df_agree["agreement_class"].value_counts().items()}
    assert summary["counts_per_class"] == expected_counts

    assert len(summary["comparison_table"]) == len(df_comp)
    assert len(summary["single_vs_agreement_table"]) == len(df_sva)
    assert len(summary["equal_size_table"]) == len(df_eq)
    assert len(summary["scenario_table"]) == len(df_scen)


def test_variants_json_valid():
    var_path = DOCS_DATA / "variants.json"
    assert var_path.exists(), "docs/data/variants.json missing"
    variants = json.loads(var_path.read_text(encoding="utf-8"))
    assert len(variants) == 624

    req_keys = {
        "site_id", "lat", "lon", "height_m", "effective_storage_m3",
        "cost_proxy", "submerged_ha", "obj_storage_good", "obj_cost_good",
        "obj_submerged_good", "pareto_front", "agreement_class",
        "ahp_score", "ml_prob", "robust",
    }
    for v in variants:
        assert req_keys.issubset(v.keys())
        _assert_finite(v["lat"], "lat")
        _assert_finite(v["lon"], "lon")
        assert LON_MIN <= v["lon"] <= LON_MAX
        assert LAT_MIN <= v["lat"] <= LAT_MAX
        for k in [
            "height_m", "effective_storage_m3", "cost_proxy", "submerged_ha",
            "obj_storage_good", "obj_cost_good", "obj_submerged_good",
            "ahp_score", "ml_prob",
        ]:
            _assert_finite(v[k], k)

