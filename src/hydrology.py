"""
hydrology.py
────────────
Hydrological runoff estimation using the SCS Curve Number (SCS-CN) method.

Note: Previously a placeholder stub; implemented in Stage 1b Step 7 so
src/optimization.py can cap geometric reservoir storage by realistic catchment runoff.

All parameters (Curve Numbers, initial abstraction ratio, storm event fraction)
are loaded from config.yaml and marked ASSUMPTION - verify.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"


def load_config(config_path: Optional[str | Path] = None) -> dict:
    """Load configuration dictionary from YAML file."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def compute_scs_cn(
    soil_texture: str,
    lulc_class: str,
    config: Optional[dict] = None,
) -> float:
    """
    Look up an assumed SCS Curve Number (CN) from soil texture and LULC class.

    Parameters
    ----------
    soil_texture : str
        E.g. 'clay', 'loamy', 'sandy', 'gravelly'.
    lulc_class : str
        E.g. 'cropland', 'scrub', 'fallow', 'barren', 'forest'.
    config : dict, optional
        Loaded config.yaml dictionary.

    Returns
    -------
    float : Curve Number clamped to physical bounds [35, 98].
            ASSUMPTION - verify against field soil/LULC hydrologic soil groups.
    """
    if config is None:
        config = load_config()
    hyd = config.get("hydrology", {})

    cn_by_soil = hyd.get("cn_by_soil", {})
    cn_lulc_adj = hyd.get("cn_lulc_adjustment", {})
    default_cn = float(hyd.get("default_cn", 75.0))
    cn_min, cn_max = hyd.get("cn_bounds", [35.0, 98.0])

    # Start from soil base CN, then add LULC adjustment
    base_cn = float(cn_by_soil.get(str(soil_texture).lower(), default_cn))
    adj = float(cn_lulc_adj.get(str(lulc_class).lower(), 0.0))
    cn = max(float(cn_min), min(float(cn_max), base_cn + adj))
    return cn


def compute_runoff_volume_m3(
    rainfall_mm: float,
    catchment_area_km2: float,
    soil_texture: str = "loamy",
    lulc_class: str = "cropland",
    config: Optional[dict] = None,
) -> tuple[float, float]:
    """
    Estimate storm runoff depth (mm) and runoff volume (m3) using SCS Curve Number.

    Formulas (metric units):
      1. P_event = rainfall_mm * storm_event_fraction           [mm]
      2. S = (25400 / CN) - 254                                 [mm]
      3. Ia = initial_abstraction_ratio * S                     [mm]
      4. Q = (P_event - Ia)^2 / (P_event - Ia + S)  if P_event > Ia else 0  [mm]
      5. runoff_volume_m3 = (Q / 1000) * (catchment_area_km2 * 1e6)        [m3]

    Returns
    -------
    (runoff_depth_mm, runoff_volume_m3)
    """
    if config is None:
        config = load_config()
    hyd = config.get("hydrology", {})

    storm_frac = float(hyd.get("storm_event_fraction", 0.15))
    ia_ratio = float(hyd.get("initial_abstraction_ratio", 0.20))

    cn = compute_scs_cn(soil_texture, lulc_class, config=config)

    # Convert annual rainfall_mm to representative design storm depth (ASSUMPTION - verify)
    p_event = max(0.0, float(rainfall_mm) * storm_frac)

    # Potential maximum retention S (mm)
    s_mm = (25400.0 / cn) - 254.0
    # Initial abstraction Ia (mm)
    ia_mm = ia_ratio * s_mm

    if p_event <= ia_mm:
        q_mm = 0.0
    else:
        q_mm = ((p_event - ia_mm) ** 2) / (p_event - ia_mm + s_mm)

    # Convert depth (mm) over catchment area (km2) to cubic meters:
    # 1 mm over 1 km2 = 0.001 m * 1,000,000 m2 = 1,000 m3
    runoff_vol_m3 = (q_mm / 1000.0) * (max(0.0, float(catchment_area_km2)) * 1_000_000.0)
    return (float(q_mm), float(runoff_vol_m3))
