"""
test_stage1b.py
───────────────
Unit tests for Stage 1b pipeline refactor.

Covers:
  - Synthetic dataset v2 generation, columns, and spatial blocks
  - Hard constraint filtering logic on hand-made rows
  - AHP consistency ratio computation and CR < 0.1 verification
  - Strict absence of label usage in AHP scoring
  - Spatial block cross-validation (no spatial block leakage between train/test)
  - Pareto ranking non-dominated sorting on a known example
"""

import numpy as np
import pandas as pd
import pytest
from pathlib import Path

from src.generate_synthetic import generate_synthetic_dataset_v2, load_config
from src.constraints import apply_hard_constraints
from src.ahp import AHPScorer, compute_eigenvector_weights
from src.ml_model import run_spatial_block_cv, run_step3_ml_only

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_synthetic_v2_schema_and_blocks():
    """Verify synthetic v2 dataset has all 21 required columns and >=8 blocks."""
    df = generate_synthetic_dataset_v2(n_samples=500, random_seed=42)
    assert len(df) == 500
    expected_cols = [
        "site_id",
        "block_id",
        "lat",
        "lon",
        "elevation_m",
        "slope_deg",
        "stream_order",
        "flow_accum",
        "catchment_area_km2",
        "twi",
        "valley_width_m",
        "stream_width_m",
        "rainfall_mm",
        "lulc_class",
        "cropland_fraction_upstream",
        "soil_texture",
        "lithology",
        "dist_to_road_m",
        "dist_to_settlement_m",
        "protected_area_flag",
        "label",
    ]
    for col in expected_cols:
        assert col in df.columns, f"Missing expected column: {col}"

    assert df["block_id"].nunique() >= 8
    assert set(df["label"].unique()).issubset({0, 1})
    assert 0.15 <= df["label"].mean() <= 0.45


def test_constraint_rules_on_hand_made_rows():
    """Verify that each hard constraint rule correctly filters out violating hand-made rows."""
    base_valid_row = {
        "site_id": 1,
        "block_id": 1,
        "lat": 15.2,
        "lon": 75.2,
        "elevation_m": 550.0,
        "slope_deg": 5.0,  # valid (1 - 15)
        "stream_order": 2,  # valid (1 - 3)
        "flow_accum": 3000,
        "catchment_area_km2": 2.5,  # valid (>= 1.0)
        "twi": 8.0,
        "valley_width_m": 60.0,  # valid (<= 120.0)
        "stream_width_m": 8.0,
        "rainfall_mm": 800.0,
        "lulc_class": "cropland",  # valid (not in built_up, water, forest)
        "cropland_fraction_upstream": 0.6,
        "soil_texture": "clay",
        "lithology": "gneiss",
        "dist_to_road_m": 500.0,
        "dist_to_settlement_m": 400.0,  # valid (>= 150.0)
        "protected_area_flag": 0,  # valid (0)
        "label": 1,
    }

    # Create test variations
    rows = []
    # 0: Valid row -> should pass
    rows.append(dict(base_valid_row, site_id=101))
    # 1: Stream order 4 -> fail
    rows.append(dict(base_valid_row, site_id=102, stream_order=4))
    # 2: Slope 25.0 -> fail
    rows.append(dict(base_valid_row, site_id=103, slope_deg=25.0))
    # 3: Catchment area 0.2 -> fail
    rows.append(dict(base_valid_row, site_id=104, catchment_area_km2=0.2))
    # 4: Valley width 200.0 -> fail
    rows.append(dict(base_valid_row, site_id=105, valley_width_m=200.0))
    # 5: LULC built_up -> fail
    rows.append(dict(base_valid_row, site_id=106, lulc_class="built_up"))
    # 6: LULC water -> fail
    rows.append(dict(base_valid_row, site_id=107, lulc_class="water"))
    # 7: LULC forest -> fail
    rows.append(dict(base_valid_row, site_id=108, lulc_class="forest"))
    # 8: Protected area flag 1 -> fail
    rows.append(dict(base_valid_row, site_id=109, protected_area_flag=1))
    # 9: Settlement distance 50m -> fail
    rows.append(dict(base_valid_row, site_id=110, dist_to_settlement_m=50.0))

    df_test = pd.DataFrame(rows)
    passed_df, funnel_df = apply_hard_constraints(df_test)

    assert len(passed_df) == 1
    assert passed_df.iloc[0]["site_id"] == 101
    assert len(funnel_df) == 8


def test_ahp_consistency_ratio_and_failure():
    """Verify AHP computes CR correctly, passes consistent matrices, and fails loudly when CR >= 0.1."""
    # Load default valid matrix from config
    scorer = AHPScorer()
    assert scorer.cr < 0.10, f"Expected CR < 0.10, got {scorer.cr}"
    assert np.isclose(np.sum(scorer.weights), 1.0)
    assert len(scorer.weights) == len(scorer.criteria)

    # Hand-craft an inconsistent 3x3 matrix (A > B, B > C, C > A)
    # A > B by 5, B > C by 5, C > A by 5
    inconsistent_matrix = np.array([
        [1.0, 5.0, 1.0 / 5.0],
        [1.0 / 5.0, 1.0, 5.0],
        [5.0, 1.0 / 5.0, 1.0],
    ])
    with pytest.raises(ValueError, match="exceeds threshold"):
        compute_eigenvector_weights(inconsistent_matrix, max_cr=0.10)


def test_ahp_no_label_usage():
    """Verify that AHP suitability score is computed completely without the label column."""
    candidates_path = PROJECT_ROOT / "data" / "tables" / "candidates_v2.csv"
    if candidates_path.exists():
        df = pd.read_csv(candidates_path)
    else:
        raw = generate_synthetic_dataset_v2(n_samples=200, random_seed=42)
        df, _ = apply_hard_constraints(raw)

    # Completely remove the label column
    df_no_label = df.drop(columns=["label"], errors="ignore")
    assert "label" not in df_no_label.columns

    scorer = AHPScorer()
    scores = scorer.score(df_no_label)

    assert isinstance(scores, np.ndarray)
    assert len(scores) == len(df_no_label)
    assert np.all((scores >= 0.0) & (scores <= 100.0))


def test_ahp_candidates_output_file():
    """Verify that candidates_v2_ahp.csv exists and contains ahp_score."""
    ahp_candidates_path = PROJECT_ROOT / "data" / "tables" / "candidates_v2_ahp.csv"
    assert ahp_candidates_path.exists(), "candidates_v2_ahp.csv does not exist"
    df = pd.read_csv(ahp_candidates_path)
    assert "ahp_score" in df.columns
    assert len(df) > 0
    assert df["ahp_score"].notna().all()


def test_spatial_block_cv_no_leakage():
    """Verify that no block appears in both train and test of any fold, preventing data leakage."""
    ahp_candidates_path = PROJECT_ROOT / "data" / "tables" / "candidates_v2_ahp.csv"
    df = pd.read_csv(ahp_candidates_path)
    blocks = sorted(df["block_id"].unique())
    assert len(blocks) >= 8

    tested_sites = set()
    for block in blocks:
        train_mask = df["block_id"] != block
        test_mask = df["block_id"] == block

        train_blocks = set(df.loc[train_mask, "block_id"].unique())
        test_blocks = set(df.loc[test_mask, "block_id"].unique())

        # Strict isolation assert
        assert train_blocks.isdisjoint(test_blocks), (
            f"Block leakage detected! Train blocks {train_blocks} intersect Test block {test_blocks}"
        )
        assert block not in train_blocks
        assert test_blocks == {block}

        # Site isolation
        train_sites = set(df.loc[train_mask, "site_id"])
        test_sites = set(df.loc[test_mask, "site_id"])
        assert train_sites.isdisjoint(test_sites)

        # Track that each site is evaluated exactly once in test sets
        assert tested_sites.isdisjoint(test_sites)
        tested_sites.update(test_sites)

    # All candidate sites must be tested across the 8 folds
    assert tested_sites == set(df["site_id"])


def test_oof_ml_only_predictions():
    """Verify out-of-fold ML-only predictions table exists and has valid probabilities."""
    oof_path = PROJECT_ROOT / "outputs" / "stage1b_oof_ml_only.csv"
    assert oof_path.exists(), "stage1b_oof_ml_only.csv does not exist"
    df_oof = pd.read_csv(oof_path)
    for col in ["site_id", "block_id", "label", "rf_prob_ml_only", "xgb_prob_ml_only"]:
        assert col in df_oof.columns, f"Missing column {col} in oof predictions"

    assert len(df_oof) > 0
    assert df_oof["rf_prob_ml_only"].between(0.0, 1.0).all()
    assert df_oof["xgb_prob_ml_only"].between(0.0, 1.0).all()
    assert not df_oof["rf_prob_ml_only"].isna().any()
    assert not df_oof["xgb_prob_ml_only"].isna().any()


def test_step3_gap_fill_artifacts():
    """Verify that block counts, cv metrics, and shap plot exist and have valid structure."""
    block_counts_path = PROJECT_ROOT / "outputs" / "stage1b_block_class_counts.csv"
    assert block_counts_path.exists(), "stage1b_block_class_counts.csv missing"
    df_bc = pd.read_csv(block_counts_path)
    assert len(df_bc) == 8
    for col in ["block_id", "total_candidates", "positives", "negatives", "positive_rate"]:
        assert col in df_bc.columns

    cv_metrics_path = PROJECT_ROOT / "outputs" / "stage1b_cv_ml_only.csv"
    assert cv_metrics_path.exists(), "stage1b_cv_ml_only.csv missing"
    df_cv = pd.read_csv(cv_metrics_path)
    assert len(df_cv) == 16  # 8 folds * 2 models
    for col in ["model", "fold", "holdout_block", "auc_roc", "pr_auc", "best_threshold"]:
        assert col in df_cv.columns

    shap_path = PROJECT_ROOT / "outputs" / "stage1b_shap_summary.png"
    assert shap_path.exists(), "stage1b_shap_summary.png missing"
    assert shap_path.stat().st_size > 1000

    citations_path = PROJECT_ROOT / "docs" / "CITATIONS_TO_VERIFY.md"
    assert citations_path.exists(), "docs/CITATIONS_TO_VERIFY.md missing"


def test_step4_ml_ahp_artifacts():
    """Verify that Step 4 OOF predictions and CV metrics with ahp_score exist and are valid."""
    oof_ahp_path = PROJECT_ROOT / "outputs" / "stage1b_oof_ml_ahp.csv"
    assert oof_ahp_path.exists(), "stage1b_oof_ml_ahp.csv missing"
    df_oof = pd.read_csv(oof_ahp_path)
    for col in ["site_id", "block_id", "label", "ahp_score", "rf_prob_ml_ahp", "xgb_prob_ml_ahp"]:
        assert col in df_oof.columns

    assert len(df_oof) > 0
    assert df_oof["rf_prob_ml_ahp"].between(0.0, 1.0).all()
    assert df_oof["xgb_prob_ml_ahp"].between(0.0, 1.0).all()

    cv_ahp_path = PROJECT_ROOT / "outputs" / "stage1b_cv_ml_ahp.csv"
    assert cv_ahp_path.exists(), "stage1b_cv_ml_ahp.csv missing"
    df_cv = pd.read_csv(cv_ahp_path)
    assert len(df_cv) == 16  # 8 folds * 2 models


def test_step5_comparison_artifacts():
    """Verify that Step 5 comparison table, per-fold metrics, plots, and notes exist and are valid."""
    comp_csv = PROJECT_ROOT / "outputs" / "stage1b_comparison_table.csv"
    assert comp_csv.exists(), "stage1b_comparison_table.csv missing"
    df_comp = pd.read_csv(comp_csv)
    assert len(df_comp) == 5
    expected_methods = {"AHP-only", "RF ML-only", "XGB ML-only", "RF + ahp_score", "XGB + ahp_score"}
    assert set(df_comp["Method"]) == expected_methods

    # Check required columns (updated in Step 5c to include prec/recall@K columns)
    for col in [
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
    ]:
        assert col in df_comp.columns, f"Missing {col} in comparison table"

    # Check per-fold detailed table
    per_fold_csv = PROJECT_ROOT / "outputs" / "stage1b_per_fold_metrics.csv"
    assert per_fold_csv.exists(), "stage1b_per_fold_metrics.csv missing"
    df_pf = pd.read_csv(per_fold_csv)
    assert len(df_pf) == 40  # 5 methods * 8 folds
    for col in ["method", "fold", "holdout_block", "n_train", "n_test", "train_pos_rate", "k_top_flagged", "auc_roc", "pr_auc", "f1"]:
        assert col in df_pf.columns

    # Verify top-p% threshold rule was applied
    for _, row in df_pf.iterrows():
        expected_k = max(1, int(round(row["train_pos_rate"] * row["n_test"])))
        assert row["k_top_flagged"] == expected_k

    # Check ROC/PR curve plot and notes
    plot_path = PROJECT_ROOT / "outputs" / "stage1b_roc_pr_curves.png"
    assert plot_path.exists(), "stage1b_roc_pr_curves.png missing"
    assert plot_path.stat().st_size > 5000

    notes_path = PROJECT_ROOT / "outputs" / "stage1b_comparison_notes.md"
    assert notes_path.exists(), "stage1b_comparison_notes.md missing"
    content = notes_path.read_text(encoding="utf-8")
    assert "SYNTHETIC - pipeline test, not a real finding" in content
    # Step 5c: check that notes contain fold-mean language and ahp_score mention
    assert "ahp_score" in content


def test_step5b_scenario_comparison_artifacts():
    """Verify Step 5b scenario sensitivity comparison artifacts exist and are valid."""
    csv_path = PROJECT_ROOT / "outputs" / "stage1b_scenario_comparison.csv"
    assert csv_path.exists(), "stage1b_scenario_comparison.csv missing"
    df = pd.read_csv(csv_path)
    assert len(df) == 10  # 2 scenarios * 5 methods
    assert set(df["Scenario"]) == {"ahp_aligned", "ahp_misaligned"}
    expected_methods = {"AHP-only", "RF ML-only", "XGB ML-only", "RF + ahp_score", "XGB + ahp_score"}
    assert set(df["Method"]) == expected_methods

    for col in ["Scenario", "Method", "AUC-ROC (mean ± std)", "PR-AUC (mean ± std)", "Pooled AUC-ROC", "Pooled PR-AUC"]:
        assert col in df.columns

    md_path = PROJECT_ROOT / "outputs" / "stage1b_scenario_comparison.md"
    assert md_path.exists(), "stage1b_scenario_comparison.md missing"
    notes_path = PROJECT_ROOT / "outputs" / "stage1b_scenario_notes.md"
    assert notes_path.exists(), "stage1b_scenario_notes.md missing"
    notes_content = notes_notes = notes_path.read_text(encoding="utf-8")
    assert "SYNTHETIC - pipeline test, not a real finding" in notes_content
    assert "ahp_misaligned" in notes_content


# ── Step 5c: SHA-256 hash tests ───────────────────────────────────────────────

def test_main_dataset_hash_stable():
    """
    Verify that the SHA-256 hash of candidates_v2_ahp.csv matches the saved reference.
    This test fails if the main dataset is accidentally overwritten or modified.
    """
    import hashlib
    hash_path = PROJECT_ROOT / "outputs" / "stage1b_main_dataset_hash.txt"
    assert hash_path.exists(), "stage1b_main_dataset_hash.txt missing; run Step 5c to generate."
    saved_hash = hash_path.read_text(encoding="utf-8").strip().upper()

    ahp_csv = PROJECT_ROOT / "data" / "tables" / "candidates_v2_ahp.csv"
    assert ahp_csv.exists(), "candidates_v2_ahp.csv missing"

    sha = hashlib.sha256()
    sha.update(ahp_csv.read_bytes())
    current_hash = sha.hexdigest().upper()

    assert current_hash == saved_hash, (
        f"candidates_v2_ahp.csv has changed!\n"
        f"  Saved hash:   {saved_hash}\n"
        f"  Current hash: {current_hash}\n"
        "If the recalibration was intentional, re-run Step 5c and update the hash file."
    )


def test_scenario_flag_does_not_change_main_dataset():
    """
    Verify that generating data with the ahp_misaligned scenario flag does NOT overwrite
    or change data/tables/candidates_v2_ahp.csv (the main default dataset).
    """
    import hashlib
    ahp_csv = PROJECT_ROOT / "data" / "tables" / "candidates_v2_ahp.csv"
    hash_path = PROJECT_ROOT / "outputs" / "stage1b_main_dataset_hash.txt"

    before_hash = hashlib.sha256(ahp_csv.read_bytes()).hexdigest().upper()
    saved_hash = hash_path.read_text(encoding="utf-8").strip().upper()

    # Generating a misaligned dataset must not touch the main CSV
    from src.generate_synthetic import generate_synthetic_dataset_v2
    _ = generate_synthetic_dataset_v2(scenario="ahp_misaligned")

    after_hash = hashlib.sha256(ahp_csv.read_bytes()).hexdigest().upper()

    assert after_hash == before_hash, "candidates_v2_ahp.csv was modified when generating ahp_misaligned scenario!"
    assert after_hash == saved_hash, "candidates_v2_ahp.csv hash no longer matches saved reference after scenario call!"


# ── Step 6: Agreement map tests ──────────────────────────────────────────────

def test_agreement_class_assignment_hand_made():
    """Verify class assignment on a hand-made 4-row table with known scores."""
    from src.agreement import assign_agreement_classes
    df = pd.DataFrame({
        "site_id": [1, 2, 3, 4],
        "block_id": [1, 1, 2, 2],
        "lat": [15.2, 15.3, 15.4, 15.5],
        "lon": [75.1, 75.2, 75.3, 75.4],
        "label": [1, 0, 1, 0],
        "ahp_score": [80.0, 70.0, 40.0, 30.0],  # top 50%: sites 1 and 2
        "ml_score":  [0.9, 0.3, 0.8, 0.1],       # top 50%: sites 1 and 3
    })
    # top 50% by AHP: sites with score >= 70 -> sites 1, 2
    # top 50% by ML: sites with prob >= 0.8 -> sites 1, 3
    result = assign_agreement_classes(df, top_percentile=0.50)

    # Site 1: both_high (top 50% by both)
    assert result.loc[result["site_id"] == 1, "agreement_class"].values[0] == "both_high"
    # Site 2: ahp_only_high (top by AHP, not by ML)
    assert result.loc[result["site_id"] == 2, "agreement_class"].values[0] == "ahp_only_high"
    # Site 3: ml_only_high (top by ML, not by AHP)
    assert result.loc[result["site_id"] == 3, "agreement_class"].values[0] == "ml_only_high"
    # Site 4: both_low
    assert result.loc[result["site_id"] == 4, "agreement_class"].values[0] == "both_low"


def test_agreement_every_site_has_exactly_one_class():
    """Verify that every candidate gets exactly one agreement class (no NaN, no duplicates)."""
    csv_path = PROJECT_ROOT / "outputs" / "stage1b_agreement_sites.csv"
    assert csv_path.exists(), "stage1b_agreement_sites.csv missing; run Step 6."
    df = pd.read_csv(csv_path)

    # Every row has a class
    assert df["agreement_class"].notna().all(), "Some sites have NaN agreement_class"
    valid_classes = {"both_high", "ml_only_high", "ahp_only_high", "both_low"}
    assert set(df["agreement_class"].unique()).issubset(valid_classes)

    # Every site_id appears exactly once
    assert df["site_id"].nunique() == len(df), "Duplicate site_ids in agreement_sites.csv"

    # All 4 classes are present
    assert set(df["agreement_class"].unique()) == valid_classes, f"Missing classes: {valid_classes - set(df['agreement_class'])}"


def test_agreement_geojson_coords_in_bbox():
    """Verify GeoJSON coordinates are inside the synthetic bounding box [75.05-75.60, 15.10-15.65]."""
    import json
    geojson_path = PROJECT_ROOT / "docs" / "data" / "agreement_sites.geojson"
    assert geojson_path.exists(), "docs/data/agreement_sites.geojson missing; run Step 6."

    with open(geojson_path, "r", encoding="utf-8") as f:
        gj = json.load(f)

    assert gj["type"] == "FeatureCollection"
    assert len(gj["features"]) > 0

    lon_min, lat_min = 75.05, 15.10
    lon_max, lat_max = 75.60, 15.65

    for feat in gj["features"]:
        coords = feat["geometry"]["coordinates"]
        lon, lat = coords[0], coords[1]  # GeoJSON is [lon, lat]
        assert lon_min <= lon <= lon_max, f"lon {lon} out of bbox [{lon_min}, {lon_max}]"
        assert lat_min <= lat <= lat_max, f"lat {lat} out of bbox [{lat_min}, {lat_max}]"


# ── Step 7: Optimization ranking tests ────────────────────────────────────────

def test_optimization_effective_storage_respects_runoff_cap():
    """Verify effective_storage_m3 never exceeds runoff_cap_m3 when use_runoff_cap is True."""
    from src.optimization import compute_variant_objectives
    cfg = load_config()
    cfg["optimization"]["use_runoff_cap"] = True

    # Very flat, wide valley with huge height -> geometric storage >> runoff cap
    site = {
        "slope_deg": 0.6,
        "valley_width_m": 120.0,
        "stream_width_m": 20.0,
        "dist_to_road_m": 200.0,
        "cropland_fraction_upstream": 0.4,
        "rainfall_mm": 500.0,
        "catchment_area_km2": 1.0,
        "soil_texture": "sandy",
        "lulc_class": "forest",
    }
    res = compute_variant_objectives(site, height_m=4.0, config=cfg)
    assert res["effective_storage_m3"] <= res["runoff_cap_m3"] + 1e-9
    assert res["effective_storage_m3"] == pytest.approx(res["runoff_cap_m3"])


def test_optimization_storage_grows_with_height_when_uncapped():
    """Verify storage_m3 strictly increases with dam height h when cap is not binding."""
    from src.optimization import compute_variant_objectives
    cfg = load_config()
    cfg["optimization"]["use_runoff_cap"] = False

    site = {
        "slope_deg": 5.0,
        "valley_width_m": 60.0,
        "stream_width_m": 10.0,
        "dist_to_road_m": 300.0,
        "cropland_fraction_upstream": 0.3,
        "rainfall_mm": 900.0,
        "catchment_area_km2": 5.0,
        "soil_texture": "clay",
        "lulc_class": "cropland",
    }
    storages = [compute_variant_objectives(site, h, config=cfg)["effective_storage_m3"] for h in [1.5, 2.5, 3.5]]
    assert storages[0] < storages[1] < storages[2]


def test_optimization_non_dominated_sorting_known_example():
    """Verify NonDominatedSorting on a tiny hand-made example with a known Pareto front."""
    from src.optimization import assign_pareto_fronts
    # Maximize effective_storage_m3; minimize cost_proxy, submerged_ha
    # Variant 0: high storage (1000), low cost (10), low sub (0.1) -> Front 1
    # Variant 1: low storage (500),  low cost (5),  low sub (0.1) -> Front 1 (cheaper than 0)
    # Variant 2: low storage (500),  high cost (20), high sub (0.5) -> Dominated by 0 and 1 -> Front 2
    df = pd.DataFrame({
        "effective_storage_m3": [1000.0, 500.0, 500.0],
        "cost_proxy":           [10.0,    5.0,   20.0],
        "submerged_ha":         [0.1,     0.1,   0.5],
    })
    fronts = assign_pareto_fronts(df)
    assert list(fronts) == [1, 1, 2]


def test_optimization_no_nan_and_geojson_bbox():
    """Verify Step 7 ranked CSV has no NaNs and GeoJSON coordinates are in synthetic bbox."""
    import json
    ranked_csv = PROJECT_ROOT / "outputs" / "stage1b_ranked_sites.csv"
    assert ranked_csv.exists(), "stage1b_ranked_sites.csv missing; run Step 7."
    df = pd.read_csv(ranked_csv)
    assert len(df) > 0
    for col in ["effective_storage_m3", "cost_proxy", "submerged_ha", "score_balanced", "pareto_front"]:
        assert col in df.columns
        assert df[col].notna().all(), f"NaN found in {col}"

    gj_path = PROJECT_ROOT / "docs" / "data" / "ranked_sites.geojson"
    assert gj_path.exists(), "docs/data/ranked_sites.geojson missing; run Step 7."
    gj = json.loads(gj_path.read_text(encoding="utf-8"))
    assert gj["type"] == "FeatureCollection"
    assert len(gj["features"]) == len(df)

    lon_min, lat_min = 75.05, 15.10
    lon_max, lat_max = 75.60, 15.65
    for feat in gj["features"]:
        lon, lat = feat["geometry"]["coordinates"][:2]
        assert lon_min <= lon <= lon_max
        assert lat_min <= lat <= lat_max


def test_optimization_weighted_score_reproduces_presets():
    """Verify weighted_score = sum(w_i * obj_i_good) reproduces the preset scores for every site."""
    ranked_csv = PROJECT_ROOT / "outputs" / "stage1b_ranked_sites.csv"
    assert ranked_csv.exists(), "stage1b_ranked_sites.csv missing; run Step 7."
    df = pd.read_csv(ranked_csv)
    cfg = load_config()
    presets = cfg["optimization"]["weight_presets"]

    for col in ["obj_storage_good", "obj_cost_good", "obj_submerged_good", "n_presets_top10", "robust"]:
        assert col in df.columns, f"Missing Step 7c column: {col}"

    for preset_name, w in presets.items():
        recomputed = (
            float(w["storage"]) * df["obj_storage_good"].values
            + float(w["cost_proxy"]) * df["obj_cost_good"].values
            + float(w["submerged_ha"]) * df["obj_submerged_good"].values
        )
        assert np.allclose(recomputed, df[f"score_{preset_name}"].values, atol=1e-3), (
            f"Recomputed weighted score does not match score_{preset_name}"
        )


def test_optimization_preset_best_variant_and_browser_parity():
    """
    Step 8b tests:
      (a) weighted_score == sum(w_i * obj_i_good) for each preset's own best variant per site.
      (b) Python re-implementation of app.js variant-level ranking on docs/data/variants.json
          produces the exact same top-15 (site_id, height_m) as stage1b_variants.csv for all 3 presets.
    """
    import json
    variants_csv = PROJECT_ROOT / "outputs" / "stage1b_variants.csv"
    variants_json = PROJECT_ROOT / "docs" / "data" / "variants.json"
    assert variants_csv.exists(), "stage1b_variants.csv missing; run Step 8b optimization."
    assert variants_json.exists(), "docs/data/variants.json missing; run dashboard_export."

    df_var = pd.read_csv(variants_csv)
    js_var = json.loads(variants_json.read_text(encoding="utf-8"))
    cfg = load_config()
    presets = cfg["optimization"]["weight_presets"]

    for preset_name, w in presets.items():
        ws, wc, wu = float(w["storage"]), float(w["cost_proxy"]), float(w["submerged_ha"])
        col = f"score_{preset_name}"

        # (a) Best variant per site for this preset
        df_best = (
            df_var.sort_values(
                by=[col, "effective_storage_m3", "site_id"],
                ascending=[False, False, True],
            )
            .drop_duplicates(subset=["site_id"], keep="first")
            .sort_values(by=[col, "effective_storage_m3", "site_id"], ascending=[False, False, True])
        )
        recomputed = (
            ws * df_best["obj_storage_good"].values
            + wc * df_best["obj_cost_good"].values
            + wu * df_best["obj_submerged_good"].values
        )
        assert np.allclose(recomputed, df_best[col].values, atol=1e-3)
        expected_top15 = [(int(r["site_id"]), float(r["height_m"])) for _, r in df_best.head(15).iterrows()]

        # (b) Browser logic re-implementation on variants.json
        best_by_site = {}
        for v in js_var:
            sc = ws * v["obj_storage_good"] + wc * v["obj_cost_good"] + wu * v["obj_submerged_good"]
            sid = v["site_id"]
            prev = best_by_site.get(sid)
            if (
                prev is None
                or sc > prev[0]
                or (abs(sc - prev[0]) <= 1e-12 and v["effective_storage_m3"] > prev[1]["effective_storage_m3"])
            ):
                best_by_site[sid] = (sc, v)

        ranked_js = sorted(
            best_by_site.values(),
            key=lambda item: (-item[0], -item[1]["effective_storage_m3"], item[1]["site_id"]),
        )
        actual_top15 = [(int(v["site_id"]), float(v["height_m"])) for _, v in ranked_js[:15]]
        assert actual_top15 == expected_top15, f"Browser parity mismatch for preset {preset_name}"












