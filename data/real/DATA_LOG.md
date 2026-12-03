# Stage 2 Real-Data Download Log (Bhairasagara Watershed)

Study area: Bhairasagara Watershed, Chikkaballapur District, Karnataka
Target CRS: EPSG:32643
Buffered WGS84 bbox: [77.57011, 13.52337, 77.86899, 13.80915]

| Dataset | Source URL | Date Accessed | Resolution | Local File | Size (bytes) | SHA-256 | Licence |
|---|---|---|---|---|---:|---|---|
| Copernicus GLO-30 DEM | https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_N13_00_E077_00_DEM/Copernicus_DSM_COG_10_N13_00_E077_00_DEM.tif | 2026-12-03 | 30 m | `data\real\raw\dem_utm.tif` | 4698654 | `779D6B873E8A26113DC96A25E518BE0CF53B96E88AA820401F7F88CAD711D7FC` | licence: UNVERIFIED |
| ESA WorldCover 2021 v200 | https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_N12E075_Map.tif | 2026-12-03 | 10 m | `data\real\raw\worldcover_utm.tif` | 968700 | `324E93DF5BC7D785B7EEAC64644149B1C3F2956F0A0D5D69E62A05573E7C0A41` | licence: UNVERIFIED |
| OSM Roads (Overpass) | https://overpass-api.de/api/interpreter | 2026-12-03 | Vector | `data\real\raw\osm_roads_utm.geojson` | 1827402 | `9F53366690C490CD095D6FDAC357712F8A21175B79C21BF04A2A176B0781234B` | licence: UNVERIFIED |
| OSM Settlements (Overpass) | https://overpass-api.de/api/interpreter | 2026-12-03 | Vector | `data\real\raw\osm_settlements_utm.geojson` | 79732 | `7EA93A7C0F5A1DBF6C6FEABF6C8A27EF315C12474B9F2143C3A39A5DA81568BC` | licence: UNVERIFIED |

- **CHIRPS Rainfall Fallback:** Download failed (`HTTP 404 for https://data.chc.ucsb.edu/products/CHIRPS-2.0/global_annual/tifs/chirps-v2.0.2011.tif`). Placeholder created at `data\real\raw\manual\rainfall_mean_mm.txt`.

- **Soil & Lithology:** Not downloaded automatically. See `DATA_SOURCES.md` for manual sources (SoilGrids, NBSS&LUP, GSI Bhukosh).
