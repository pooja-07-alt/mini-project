# Real-Data Checklist (Stages 2–6)

Before claiming any real-world hydrological or engineering findings, complete every item below when transitioning from synthetic data to real Karnataka watershed data:

- [ ] **Re-check constraint rules against real dam locations:** Run `src/constraints.py` on real geocoded check dam points and report exactly how many real dams are removed by each constraint rule. **Do not tune constraint thresholds on labels without recording it in `DECISIONS.md`.**
- [ ] **Build labels with an independent negative-sampling rule:** Combine verified existing check dam points (`label = 1`) with non-dam stream pixels (`label = 0`) sampled via an explicit, spatially documented rule (e.g., minimum buffer distance from existing dams) to avoid label contamination.
- [ ] **Define spatial blocks from real sub-watersheds:** Replace synthetic grid blocks with hydrologically meaningful sub-watershed polygons (derived from the DEM / watershed boundaries) for leave-one-watershed-out CV.
- [ ] **Estimate real prevalence:** Compute the actual positive rate of post-constraint real stream candidates rather than assuming `0.30`.
- [ ] **Replace slope-based reservoir volume with DEM-based volume:** Compute stage–storage curves directly from the 30 m DEM (`data/raw/dem_srtm_30m.tif`) for each candidate site and dam height.
- [ ] **Verify every item in `docs/CITATIONS_TO_VERIFY.md`:** Check C-01 through C-08 against official Karnataka Minor Irrigation / Watershed Development Department manuals and peer-reviewed literature, updating `config.yaml` where needed.
- [ ] **Run AHP weight sensitivity analysis:** Randomly perturb the AHP pairwise comparison matrix (while keeping `CR < 0.10`) and recompute site rankings to test sensitivity to expert judgement.
- [ ] **Switch off the SYNTHETIC banner only when real data is loaded:** Update `docs/config.json` to `{"synthetic_banner": false}` and re-export all `docs/data/` files via `python -m src.dashboard_export`.
