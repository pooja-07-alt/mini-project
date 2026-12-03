"""
calibrate_intercept.py - binary-search intercepts for ahp_aligned and ahp_misaligned
Run from project root: .venv/Scripts/python src/calibrate_intercept.py
"""
import numpy as np
import pandas as pd
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.constraints import apply_hard_constraints, load_config

cfg = load_config()
target = cfg.get("synthetic_v2", {}).get("target_positive_rate", 0.30)
syn_cfg = cfg.get("synthetic_v2", {})
n = 3000
seed = 42

def compute_rate(scenario, intercept_aligned, intercept_misaligned, n=3000, seed=42):
    """Generate dataset with custom intercepts and return post-constraint positive rate."""
    rng = np.random.default_rng(seed)
    lat_min, lat_max = syn_cfg.get("lat_range", [15.10, 15.65])
    lon_min, lon_max = syn_cfg.get("lon_range", [75.05, 75.60])

    lat = rng.uniform(lat_min, lat_max, size=n)
    lon = rng.uniform(lon_min, lon_max, size=n)
    lat_mid = (lat_min + lat_max) / 2.0
    lon_cuts = np.linspace(lon_min, lon_max, 5)
    lat_bin = np.where(lat >= lat_mid, 1, 0)
    lon_bin = np.clip(np.digitize(lon, lon_cuts[1:-1]), 0, 3)
    block_id = (lat_bin * 4 + lon_bin + 1).astype(int)

    rel_elev = (lat - lat_min) / (lat_max - lat_min) * 180 + (lon - lon_min) / (lon_max - lon_min) * 120
    elevation_m = 500.0 + rel_elev + rng.normal(0, 25, size=n)
    slope_deg = np.clip(rng.exponential(scale=5.5, size=n) + 0.5, 0.5, 32.0)
    stream_order = rng.choice([1, 2, 3, 4, 5], p=[0.42, 0.32, 0.16, 0.07, 0.03], size=n)
    base_fa = np.exp(stream_order * 1.5 + 4.0)
    flow_accum = (base_fa * rng.lognormal(0.0, 0.5, size=n)).round(0).astype(int)
    catchment_area_km2 = np.clip(flow_accum * 0.0009 * rng.uniform(0.85, 1.15, size=n), 0.1, 150.0)
    slope_rad = np.radians(np.clip(slope_deg, 0.5, 45.0))
    twi = np.clip(np.log(np.maximum(flow_accum, 1.0) / np.tan(slope_rad)) * 0.8 + rng.normal(0, 0.5, size=n), 2.0, 18.0)
    valley_width_m = np.clip(rng.normal(60.0 + stream_order * 15.0, 25.0, size=n), 15.0, 250.0)
    stream_width_m = np.clip(rng.normal(4.0 + stream_order * 3.5, 3.0, size=n), 1.5, 45.0)
    rainfall_mm = np.clip(720.0 + (lat - lat_min) * 200.0 + rng.normal(0, 40, size=n), 500.0, 1300.0)

    lulc_classes = ["cropland", "scrub", "grassland", "forest", "built_up", "water"]
    lulc_probs = [0.52, 0.22, 0.12, 0.07, 0.04, 0.03]
    lulc_class = rng.choice(lulc_classes, p=lulc_probs, size=n)
    cropland_fraction_upstream = rng.beta(a=3.5, b=2.0, size=n)
    soil_textures = ["clay", "loamy", "sandy", "gravelly"]
    soil_texture = rng.choice(soil_textures, p=[0.40, 0.40, 0.12, 0.08], size=n)
    lithologies = ["gneiss", "granite", "basalt", "sandstone", "alluvium"]
    lithology = rng.choice(lithologies, p=[0.35, 0.30, 0.18, 0.10, 0.07], size=n)
    dist_to_road_m = rng.lognormal(mean=6.2, sigma=0.8, size=n).clip(20.0, 6000.0)
    dist_to_settlement_m = rng.lognormal(mean=6.9, sigma=0.7, size=n).clip(50.0, 10000.0)
    protected_area_flag = np.where(
        (lulc_class == "forest") & (rng.uniform(0, 1, size=n) < 0.45), 1,
        np.where(rng.uniform(0, 1, size=n) < 0.03, 1, 0)
    ).astype(int)

    unobserved_factor = rng.standard_normal(size=n)
    slope_suit = 1.0 - np.abs(slope_deg - 5.5) / 5.0
    fa_suit = (np.log1p(flow_accum) - 8.0) / 1.2
    twi_suit = (twi - 8.0) / 1.8
    rf_suit = (rainfall_mm - 750.0) / 80.0
    soil_map = {"clay": 1.0, "loamy": 0.7, "sandy": -0.7, "gravelly": -1.0}
    lith_map = {"gneiss": 0.9, "granite": 0.8, "basalt": 0.4, "sandstone": -0.5, "alluvium": -0.8}
    soil_suit = np.array([soil_map[s] for s in soil_texture])
    lith_suit = np.array([lith_map[l] for l in lithology])
    road_suit = 1.0 - (np.log1p(dist_to_road_m) - 4.0) / 2.5
    vw_suit = 1.0 - (valley_width_m - 60.0) / 60.0
    penalty = np.zeros(n)
    penalty[lulc_class == "built_up"] -= 4.0
    penalty[lulc_class == "water"] -= 4.0
    penalty[lulc_class == "forest"] -= 2.0
    penalty[protected_area_flag == 1] -= 5.0
    penalty[stream_order > 3] -= 2.5

    if scenario == "ahp_misaligned":
        intercept = intercept_misaligned
        latent_z = (
            0.4 * slope_suit + 0.5 * fa_suit + 0.5 * twi_suit + 2.2 * rf_suit +
            1.6 * soil_suit + 1.8 * lith_suit + 0.5 * road_suit + 0.4 * vw_suit +
            1.0 * unobserved_factor + penalty + intercept
        )
    else:
        intercept = intercept_aligned
        latent_z = (
            1.6 * slope_suit + 1.5 * fa_suit + 1.2 * twi_suit + 1.2 * rf_suit +
            1.0 * soil_suit + 0.9 * lith_suit + 0.8 * road_suit + 0.6 * vw_suit +
            1.0 * unobserved_factor + penalty + intercept
        )

    noise = rng.logistic(loc=0.0, scale=0.35, size=n)
    prob_true = 1.0 / (1.0 + np.exp(-(latent_z + noise)))
    label = (rng.uniform(0, 1, size=n) < prob_true).astype(int)

    df = pd.DataFrame({
        "site_id": np.arange(1, n + 1), "block_id": block_id,
        "lat": lat.round(5), "lon": lon.round(5), "elevation_m": elevation_m.round(1),
        "slope_deg": slope_deg.round(2), "stream_order": stream_order,
        "flow_accum": flow_accum, "catchment_area_km2": catchment_area_km2.round(2),
        "twi": twi.round(3), "valley_width_m": valley_width_m.round(1),
        "stream_width_m": stream_width_m.round(1), "rainfall_mm": rainfall_mm.round(1),
        "lulc_class": lulc_class, "cropland_fraction_upstream": cropland_fraction_upstream.round(3),
        "soil_texture": soil_texture, "lithology": lithology,
        "dist_to_road_m": dist_to_road_m.round(1), "dist_to_settlement_m": dist_to_settlement_m.round(1),
        "protected_area_flag": protected_area_flag, "label": label,
    })
    cand, _ = apply_hard_constraints(df, cfg)
    return cand["label"].mean()

# Binary search for aligned intercept
print("Binary-searching intercept for ahp_aligned (target=0.30)...")
lo, hi = -6.0, -1.0
for _ in range(20):
    mid = (lo + hi) / 2
    r = compute_rate("ahp_aligned", mid, -1.8)
    if r > target:
        hi = mid
    else:
        lo = mid
aligned_intercept = round((lo + hi) / 2, 4)
print(f"  Found aligned_intercept = {aligned_intercept}, rate={compute_rate('ahp_aligned', aligned_intercept, -1.8):.4f}")

print("\nBinary-searching intercept for ahp_misaligned (target=0.30)...")
lo, hi = -7.0, -1.0
for _ in range(20):
    mid = (lo + hi) / 2
    r = compute_rate("ahp_misaligned", -1.8, mid)
    if r > target:
        hi = mid
    else:
        lo = mid
misaligned_intercept = round((lo + hi) / 2, 4)
print(f"  Found misaligned_intercept = {misaligned_intercept}, rate={compute_rate('ahp_misaligned', -1.8, misaligned_intercept):.4f}")
