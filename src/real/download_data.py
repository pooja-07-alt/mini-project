"""
download_data.py
────────────────
Stage 2 Step 2: Download open geospatial datasets for the Bhairasagara watershed
(no login required), clip to the AOI bbox + buffer, reproject to config['real']['crs'],
and log provenance in data/real/DATA_LOG.md.

Datasets:
  1. Copernicus GLO-30 DEM (30 m) from AWS Open Data
  2. ESA WorldCover 2021 v200 (10 m) from AWS Open Data
  3. OpenStreetMap roads & settlements via Overpass API
  4. CHIRPS v2.0 annual rainfall (2011-2020); creates manual placeholder if unavailable
  5. Soil & lithology are NOT downloaded automatically (documented in DATA_SOURCES.md)
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
from pathlib import Path
from typing import Optional

import geopandas as gpd
import numpy as np
import pyproj
import rasterio
from rasterio.mask import mask as rio_mask
from rasterio.warp import Resampling, calculate_default_transform, reproject
import requests
from shapely.geometry import LineString, Point, Polygon, box
import yaml

from src.real.setup_check import validate_real_aoi_or_pour_point

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent.parent / "config.yaml"


def load_config(config_path: Optional[str | Path] = None) -> dict:
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def compute_aoi_bboxes(config: dict, project_root: Path) -> tuple[tuple[float, float, float, float], tuple[float, float, float, float]]:
    """
    Compute the buffered study-area bounding box in:
      1. target CRS (EPSG:32643, meters)
      2. WGS84 (EPSG:4326, lon/lat degrees)
    """
    real_cfg = config["real"]
    target_crs = real_cfg["crs"]
    buf_m = float(real_cfg.get("aoi_buffer_m", 1000))
    aoi_path = project_root / real_cfg["aoi_polygon_path"]

    to_utm = pyproj.Transformer.from_crs("EPSG:4326", target_crs, always_xy=True)
    to_wgs = pyproj.Transformer.from_crs(target_crs, "EPSG:4326", always_xy=True)

    if aoi_path.exists():
        gdf = gpd.read_file(aoi_path).to_crs(target_crs)
        minx, miny, maxx, maxy = gdf.total_bounds
        utm_bbox = (minx - buf_m, miny - buf_m, maxx + buf_m, maxy + buf_m)
    else:
        lon = float(real_cfg["pour_point_lon"])
        lat = float(real_cfg["pour_point_lat"])
        cx, cy = to_utm.transform(lon, lat)
        half_m = float(real_cfg.get("download_bbox_radius_km", 15.0)) * 1000.0 + buf_m
        utm_bbox = (cx - half_m, cy - half_m, cx + half_m, cy + half_m)

    lon_min, lat_min = to_wgs.transform(utm_bbox[0], utm_bbox[1])
    lon_max, lat_max = to_wgs.transform(utm_bbox[2], utm_bbox[3])
    return utm_bbox, (lon_min, lat_min, lon_max, lat_max)


def _tile_coords_1deg(wgs_bbox: tuple[float, float, float, float]) -> list[tuple[int, int]]:
    lon_min, lat_min, lon_max, lat_max = wgs_bbox
    lats = range(math.floor(lat_min), math.floor(lat_max) + 1)
    lons = range(math.floor(lon_min), math.floor(lon_max) + 1)
    return [(la, lo) for la in lats for lo in lons]


def _tile_coords_3deg(wgs_bbox: tuple[float, float, float, float]) -> list[tuple[int, int]]:
    lon_min, lat_min, lon_max, lat_max = wgs_bbox
    lats = range(3 * math.floor(lat_min / 3.0), 3 * math.floor(lat_max / 3.0) + 1, 3)
    lons = range(3 * math.floor(lon_min / 3.0), 3 * math.floor(lon_max / 3.0) + 1, 3)
    return [(la, lo) for la in lats for lo in lons]


def _clip_and_reproject_cog(
    urls: list[str],
    wgs_bbox: tuple[float, float, float, float],
    target_crs: str,
    out_path: Path,
    resampling: Resampling,
    target_res_m: Optional[float] = None,
) -> tuple[bool, str, list[str]]:
    """
    Read COG tile(s) over HTTP via rasterio, clip to wgs_bbox, and reproject to target_crs.
    Returns (success, error_msg, used_urls).
    """
    geom_wgs = [box(*wgs_bbox).__geo_interface__]
    used_urls = []
    # For single-tile study areas (1x1 deg or 3x3 deg), read directly from first matching tile
    # or merge if multiple tiles overlap.
    arrays = []
    src_metas = []
    try:
        for url in urls:
            # Verify URL is reachable with HEAD first for clean error reporting
            r = requests.head(url, timeout=30, allow_redirects=True)
            if r.status_code != 200:
                return False, f"HTTP {r.status_code} for {url}", used_urls
            used_urls.append(url)
            with rasterio.open(url) as src:
                clipped, clipped_transform = rio_mask(src, geom_wgs, crop=True)
                meta = src.meta.copy()
                meta.update({
                    "height": clipped.shape[1],
                    "width": clipped.shape[2],
                    "transform": clipped_transform,
                })
                arrays.append(clipped)
                src_metas.append(meta)

        if not arrays:
            return False, "No tiles found for bounding box", used_urls

        # Use first tile if 1 tile covers bbox (standard for ~30km watershed), else mosaic
        if len(arrays) == 1:
            data = arrays[0]
            meta = src_metas[0]
        else:
            # Write temporary clipped GeoTIFFs in memory or temp dir and merge
            from rasterio.merge import merge
            tmp_files = []
            for idx, (arr, m) in enumerate(zip(arrays, src_metas)):
                tp = out_path.parent / f"_tmp_{out_path.stem}_{idx}.tif"
                with rasterio.open(tp, "w", **m) as dst:
                    dst.write(arr)
                tmp_files.append(tp)
            srcs = [rasterio.open(tp) for tp in tmp_files]
            data, merged_tf = merge(srcs)
            meta = srcs[0].meta.copy()
            meta.update({"height": data.shape[1], "width": data.shape[2], "transform": merged_tf})
            for s in srcs:
                s.close()
            for tp in tmp_files:
                tp.unlink(missing_ok=True)

        # Reproject clipped raster to target_crs
        src_crs = meta["crs"]
        src_tf = meta["transform"]
        src_h, src_w = meta["height"], meta["width"]
        west, south, east, north = rasterio.transform.array_bounds(src_h, src_w, src_tf)
        dst_tf, dst_w, dst_h = calculate_default_transform(
            src_crs, target_crs, src_w, src_h, west, south, east, north,
            resolution=target_res_m,
        )
        dst_meta = meta.copy()
        dst_meta.update({
            "driver": "GTiff",
            "crs": target_crs,
            "transform": dst_tf,
            "width": dst_w,
            "height": dst_h,
            "compress": "lzw",
        })
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(out_path, "w", **dst_meta) as dst:
            for b in range(1, meta["count"] + 1):
                reproject(
                    source=data[b - 1],
                    destination=rasterio.band(dst, b),
                    src_transform=src_tf,
                    src_crs=src_crs,
                    dst_transform=dst_tf,
                    dst_crs=target_crs,
                    resampling=resampling,
                )
        return True, "", used_urls
    except Exception as exc:
        return False, str(exc), used_urls


def download_osm_overpass(
    wgs_bbox: tuple[float, float, float, float],
    target_crs: str,
    overpass_url: str,
    roads_out: Path,
    settlements_out: Path,
    timeout_sec: int = 120,
) -> tuple[bool, str, int, int]:
    """Download OSM highways and residential/place features via Overpass API."""
    lon_min, lat_min, lon_max, lat_max = wgs_bbox
    bbox_str = f"{lat_min:.6f},{lon_min:.6f},{lat_max:.6f},{lon_max:.6f}"
    query = f"""
    [out:json][timeout:{timeout_sec}];
    (
      way["highway"]({bbox_str});
      node["place"]({bbox_str});
      way["landuse"="residential"]({bbox_str});
    );
    out body;
    >;
    out skel qt;
    """
    try:
        headers = {
            "User-Agent": "checkdam-siting-bhairasagara/1.0",
            "Accept": "application/json",
        }
        resp = requests.post(overpass_url, data={"data": query}, headers=headers, timeout=timeout_sec)
        if resp.status_code != 200:
            return False, f"Overpass HTTP {resp.status_code}: {resp.text[:200]}", 0, 0
        payload = resp.json()
        elements = payload.get("elements", [])

        nodes = {el["id"]: (el["lon"], el["lat"]) for el in elements if el["type"] == "node"}

        road_rows = []
        sett_rows = []
        for el in elements:
            tags = el.get("tags", {})
            if el["type"] == "way" and "highway" in tags:
                coords = [nodes[nid] for nid in el.get("nodes", []) if nid in nodes]
                if len(coords) >= 2:
                    road_rows.append({"osm_id": el["id"], "highway": tags["highway"], "geometry": LineString(coords)})
            elif el["type"] == "node" and "place" in tags:
                sett_rows.append({
                    "osm_id": el["id"],
                    "kind": f"place:{tags['place']}",
                    "name": tags.get("name", ""),
                    "geometry": Point(el["lon"], el["lat"]),
                })
            elif el["type"] == "way" and tags.get("landuse") == "residential":
                coords = [nodes[nid] for nid in el.get("nodes", []) if nid in nodes]
                if len(coords) >= 4:
                    sett_rows.append({
                        "osm_id": el["id"],
                        "kind": "landuse:residential",
                        "name": tags.get("name", ""),
                        "geometry": Polygon(coords),
                    })

        roads_out.parent.mkdir(parents=True, exist_ok=True)
        gdf_roads = gpd.GeoDataFrame(road_rows, crs="EPSG:4326").to_crs(target_crs) if road_rows else gpd.GeoDataFrame(columns=["osm_id", "highway", "geometry"], crs=target_crs)
        gdf_roads.to_file(roads_out, driver="GeoJSON")

        gdf_sett = gpd.GeoDataFrame(sett_rows, crs="EPSG:4326").to_crs(target_crs) if sett_rows else gpd.GeoDataFrame(columns=["osm_id", "kind", "name", "geometry"], crs=target_crs)
        gdf_sett.to_file(settlements_out, driver="GeoJSON")

        return True, "", len(gdf_roads), len(gdf_sett)
    except Exception as exc:
        return False, str(exc), 0, 0


def download_chirps_mean(
    config: dict,
    wgs_bbox: tuple[float, float, float, float],
    target_crs: str,
    out_raster: Path,
    manual_placeholder: Path,
) -> tuple[bool, str, Optional[float]]:
    """
    Attempt to read CHIRPS v2.0 annual rasters (2011-2020) over HTTP, clip to bbox,
    compute multi-year mean annual rainfall (mm), and reproject to target_crs.
    On failure, creates manual_placeholder and returns (False, error_msg, None).
    """
    dl = config["real"]["downloads"]
    tmpl = dl["chirps_url_template"]
    years = [int(y) for y in dl["chirps_years"]]
    geom_wgs = [box(*wgs_bbox).__geo_interface__]

    stacks = []
    meta_ref = None
    try:
        for yr in years:
            url = tmpl.format(year=yr)
            r = requests.head(url, timeout=30, allow_redirects=True)
            if r.status_code != 200:
                raise RuntimeError(f"HTTP {r.status_code} for {url}")
            with rasterio.open(url) as src:
                arr, tf = rio_mask(src, geom_wgs, crop=True)
                band = arr[0].astype(float)
                if src.nodata is not None:
                    band[band == src.nodata] = np.nan
                stacks.append(band)
                if meta_ref is None:
                    meta_ref = src.meta.copy()
                    meta_ref.update({
                        "height": arr.shape[1],
                        "width": arr.shape[2],
                        "transform": tf,
                        "dtype": "float32",
                        "nodata": -9999.0,
                    })

        mean_arr = np.nanmean(np.stack(stacks, axis=0), axis=0).astype("float32")
        mean_val = float(np.nanmean(mean_arr))

        # Reproject to target_crs
        src_crs = meta_ref["crs"]
        src_tf = meta_ref["transform"]
        west, south, east, north = rasterio.transform.array_bounds(meta_ref["height"], meta_ref["width"], src_tf)
        dst_tf, dst_w, dst_h = calculate_default_transform(
            src_crs, target_crs, meta_ref["width"], meta_ref["height"], west, south, east, north
        )
        dst_meta = meta_ref.copy()
        dst_meta.update({
            "driver": "GTiff",
            "crs": target_crs,
            "transform": dst_tf,
            "width": dst_w,
            "height": dst_h,
            "compress": "lzw",
        })
        out_raster.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(out_raster, "w", **dst_meta) as dst:
            reproject(
                source=mean_arr,
                destination=rasterio.band(dst, 1),
                src_transform=src_tf,
                src_crs=src_crs,
                dst_transform=dst_tf,
                dst_crs=target_crs,
                resampling=Resampling.bilinear,
            )
        return True, "", mean_val
    except Exception as exc:
        manual_placeholder.parent.mkdir(parents=True, exist_ok=True)
        manual_placeholder.write_text(
            "# Put a single number (mean annual rainfall in mm) for Chikkaballapur taluk from IMD or KSNDMC.\n"
            "# Example: 745.0\n",
            encoding="utf-8",
        )
        return False, str(exc), None


def run_downloads(config: Optional[dict] = None) -> list[dict]:
    if config is None:
        config = load_config()
    root = Path(__file__).resolve().parent.parent.parent
    validate_real_aoi_or_pour_point(config, project_root=root)

    real_cfg = config["real"]
    target_crs = real_cfg["crs"]
    paths = real_cfg["paths"]
    raw_dir = root / paths["raw_dir"]
    manual_dir = root / paths["manual_dir"]
    raw_dir.mkdir(parents=True, exist_ok=True)
    manual_dir.mkdir(parents=True, exist_ok=True)

    utm_bbox, wgs_bbox = compute_aoi_bboxes(config, root)
    print(f"Buffered WGS84 bbox: {[round(x, 5) for x in wgs_bbox]}")
    print(f"Buffered {target_crs} bbox: {[round(x, 1) for x in utm_bbox]}")

    dl = real_cfg["downloads"]
    now_str = datetime.date.today().isoformat()
    log_entries = []

    # 1. Copernicus GLO-30 DEM (30 m)
    dem_tiles = _tile_coords_1deg(wgs_bbox)
    dem_urls = [
        dl["copernicus_dem_url_template"].format(
            ns="N" if la >= 0 else "S", lat=abs(la),
            ew="E" if lo >= 0 else "W", lon=abs(lo),
        )
        for la, lo in dem_tiles
    ]
    dem_out = raw_dir / "dem_utm.tif"
    ok, err, used = _clip_and_reproject_cog(
        dem_urls, wgs_bbox, target_crs, dem_out, Resampling.bilinear, target_res_m=30.0
    )
    if ok:
        print(f"[DEM] Saved {dem_out.name} ({dem_out.stat().st_size} bytes)")
        log_entries.append({
            "dataset": "Copernicus GLO-30 DEM",
            "url": "; ".join(used),
            "date": now_str,
            "resolution": "30 m",
            "file": str(dem_out.relative_to(root)),
            "size_bytes": dem_out.stat().st_size,
            "sha256": sha256_file(dem_out),
            "licence": "licence: UNVERIFIED",
        })
    else:
        print(f"[DEM] FAILED: {err}")
        print(f"  -> Please download Copernicus GLO-30 DEM manually into {manual_dir.relative_to(root)}/dem.tif")

    # 2. ESA WorldCover 2021 v200 (10 m)
    wc_tiles = _tile_coords_3deg(wgs_bbox)
    wc_urls = [
        dl["worldcover_url_template"].format(
            ns="N" if la >= 0 else "S", lat=abs(la),
            ew="E" if lo >= 0 else "W", lon=abs(lo),
        )
        for la, lo in wc_tiles
    ]
    wc_out = raw_dir / "worldcover_utm.tif"
    ok_wc, err_wc, used_wc = _clip_and_reproject_cog(
        wc_urls, wgs_bbox, target_crs, wc_out, Resampling.nearest, target_res_m=10.0
    )
    if ok_wc:
        print(f"[WorldCover] Saved {wc_out.name} ({wc_out.stat().st_size} bytes)")
        log_entries.append({
            "dataset": "ESA WorldCover 2021 v200",
            "url": "; ".join(used_wc),
            "date": now_str,
            "resolution": "10 m",
            "file": str(wc_out.relative_to(root)),
            "size_bytes": wc_out.stat().st_size,
            "sha256": sha256_file(wc_out),
            "licence": "licence: UNVERIFIED",
        })
    else:
        print(f"[WorldCover] FAILED: {err_wc}")
        print(f"  -> Please download ESA WorldCover tile manually into {manual_dir.relative_to(root)}/worldcover.tif")

    # 3. OpenStreetMap roads & settlements (Overpass API)
    roads_out = raw_dir / "osm_roads_utm.geojson"
    sett_out = raw_dir / "osm_settlements_utm.geojson"
    ok_osm, err_osm, n_roads, n_sett = download_osm_overpass(
        wgs_bbox, target_crs, dl["overpass_url"], roads_out, sett_out,
        timeout_sec=int(dl.get("request_timeout_sec", 120)),
    )
    if ok_osm:
        print(f"[OSM] Saved {n_roads} roads & {n_sett} settlements")
        for label, fp in [("OSM Roads (Overpass)", roads_out), ("OSM Settlements (Overpass)", sett_out)]:
            log_entries.append({
                "dataset": label,
                "url": dl["overpass_url"],
                "date": now_str,
                "resolution": "Vector",
                "file": str(fp.relative_to(root)),
                "size_bytes": fp.stat().st_size,
                "sha256": sha256_file(fp),
                "licence": "licence: UNVERIFIED",
            })
    else:
        print(f"[OSM] FAILED: {err_osm}")
        print(f"  -> Please download OSM Karnataka extract manually into {manual_dir.relative_to(root)}/")

    # 4. CHIRPS v2.0 annual rainfall (2011-2020)
    chirps_out = raw_dir / "chirps_mean_2011_2020_utm.tif"
    rain_txt = manual_dir / "rainfall_mean_mm.txt"
    ok_ch, err_ch, mean_rain = download_chirps_mean(config, wgs_bbox, target_crs, chirps_out, rain_txt)
    if ok_ch:
        print(f"[CHIRPS] Saved {chirps_out.name} (mean annual rainfall = {mean_rain:.1f} mm)")
        log_entries.append({
            "dataset": "CHIRPS v2.0 Annual (2011-2020 mean)",
            "url": dl["chirps_url_template"],
            "date": now_str,
            "resolution": "0.05 deg (~5 km)",
            "file": str(chirps_out.relative_to(root)),
            "size_bytes": chirps_out.stat().st_size,
            "sha256": sha256_file(chirps_out),
            "licence": "licence: UNVERIFIED",
        })
    else:
        print(f"[CHIRPS] FAILED: {err_ch}")
        print(f"  -> Created placeholder {rain_txt.relative_to(root)}. Please enter mean annual rainfall (mm) for Chikkaballapur taluk from IMD or KSNDMC.")

    # Write data/real/DATA_LOG.md
    log_path = root / paths["data_log_md"]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Stage 2 Real-Data Download Log (Bhairasagara Watershed)",
        "",
        f"Study area: {real_cfg['study_area_name']}",
        f"Target CRS: {target_crs}",
        f"Buffered WGS84 bbox: {[round(x, 5) for x in wgs_bbox]}",
        "",
        "| Dataset | Source URL | Date Accessed | Resolution | Local File | Size (bytes) | SHA-256 | Licence |",
        "|---|---|---|---|---|---:|---|---|",
    ]
    for e in log_entries:
        lines.append(
            f"| {e['dataset']} | {e['url']} | {e['date']} | {e['resolution']} | "
            f"`{e['file']}` | {e['size_bytes']} | `{e['sha256']}` | {e['licence']} |"
        )
    if not ok_ch:
        lines.extend([
            "",
            f"- **CHIRPS Rainfall Fallback:** Download failed (`{err_ch}`). Placeholder created at `{rain_txt.relative_to(root)}`.",
        ])
    lines.extend([
        "",
        "- **Soil & Lithology:** Not downloaded automatically. See `DATA_SOURCES.md` for manual sources (SoilGrids, NBSS&LUP, GSI Bhukosh).",
    ])
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote provenance log -> {log_path.relative_to(root)}")
    return log_entries


def main():
    parser = argparse.ArgumentParser(description="Stage 2 Step 2: Download real-data layers.")
    parser.add_argument("--config", type=str, default="config.yaml")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent.parent
    cfg = load_config(root / args.config)
    run_downloads(cfg)


if __name__ == "__main__":
    main()
