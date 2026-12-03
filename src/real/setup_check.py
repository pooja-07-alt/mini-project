"""
setup_check.py
──────────────
Stage 2 Step 1: Verify real-data study area configuration before downloading or processing.

Rule: Never guess a study-area location. Either:
  1. Place a GeoJSON polygon at config['real']['aoi_polygon_path']
     (default: data/real/raw/manual/aoi.geojson), OR
  2. Set both real.pour_point_lon and real.pour_point_lat in config.yaml.

If neither is provided, this script stops loudly and prints instructions.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent.parent / "config.yaml"


def load_config(config_path: Optional[str | Path] = None) -> dict:
    """Load configuration dictionary from YAML file."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def validate_real_aoi_or_pour_point(config: Optional[dict] = None, project_root: Optional[Path] = None) -> dict:
    """
    Check that either an AOI polygon file exists OR pour_point_lon/lat are set.
    Returns a summary dict if valid; otherwise raises ValueError with clear instructions.
    """
    if config is None:
        config = load_config()
    if project_root is None:
        project_root = Path(__file__).resolve().parent.parent.parent

    real_cfg = config.get("real", {})
    aoi_rel = real_cfg.get("aoi_polygon_path", "data/real/raw/manual/aoi.geojson")
    aoi_path = project_root / aoi_rel
    lon = real_cfg.get("pour_point_lon")
    lat = real_cfg.get("pour_point_lat")

    has_aoi = aoi_path.exists()
    has_pour_point = (lon is not None) and (lat is not None)

    if not has_aoi and not has_pour_point:
        raise ValueError(
            "STOPPED (Stage 2 Step 1): Neither an AOI polygon nor a pour point is set.\n"
            "Do NOT guess the location. Please provide ONE of the following:\n"
            f"  Option A: Save your watershed/AOI polygon GeoJSON to: {aoi_rel}\n"
            "  Option B: Set real.pour_point_lon and real.pour_point_lat (WGS84 decimal degrees) in config.yaml."
        )

    return {
        "study_area_name": real_cfg.get("study_area_name"),
        "crs": real_cfg.get("crs"),
        "has_aoi": has_aoi,
        "aoi_path": str(aoi_path) if has_aoi else None,
        "has_pour_point": has_pour_point,
        "pour_point_lon": lon,
        "pour_point_lat": lat,
    }


def main():
    parser = argparse.ArgumentParser(description="Validate Stage 2 real-data AOI/pour-point config.")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent.parent
    cfg = load_config(root / args.config)
    info = validate_real_aoi_or_pour_point(cfg, project_root=root)
    print("Stage 2 Step 1 check PASSED:", info)


if __name__ == "__main__":
    main()
