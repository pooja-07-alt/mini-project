"""Tests for Stage 2 Step 1 configuration and AOI/pour-point guard."""

from pathlib import Path
import pytest
import yaml

from src.real.setup_check import validate_real_aoi_or_pour_point

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_real_config_section_present():
    cfg = yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))
    assert "real" in cfg
    real = cfg["real"]
    assert real["crs"] == "EPSG:32643"
    assert real["aoi_polygon_path"] == "data/real/raw/manual/aoi.geojson"
    assert real["aoi_buffer_m"] == 1000
    assert real["stream_threshold_km2"] == 0.5
    assert real["candidate_spacing_m"] == 100


def test_missing_aoi_and_pour_point_stops_loudly(tmp_path):
    cfg = {
        "real": {
            "study_area_name": "Bhairasagara",
            "crs": "EPSG:32643",
            "aoi_polygon_path": "data/real/raw/manual/aoi.geojson",
            "pour_point_lon": None,
            "pour_point_lat": None,
        }
    }
    with pytest.raises(ValueError, match="Neither an AOI polygon nor a pour point is set"):
        validate_real_aoi_or_pour_point(cfg, project_root=tmp_path)
