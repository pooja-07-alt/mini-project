"""
run_pipeline.py
───────────────
End-to-end Stage 1b pipeline entry point.

Usage:
  python -m src.run_pipeline --config config.yaml
  python -m src.run_pipeline --config config.yaml --skip-scenarios

Runs all Stage 1b steps in sequence:
  0. Generate synthetic v2 candidates (src.generate_synthetic)
  1. Hard constraint filtering (src.constraints)
  2. AHP scoring with CR < 0.10 check (src.ahp)
  3-4. ML-only and ML+AHP spatial block CV (src.ml_model)
  5 & 5b. 5-method comparison & scenario sensitivity (src.evaluation)
  6 & 6b. AHP/ML agreement map & equal-size comparison (src.agreement)
  7 & 7b. Multi-objective optimization ranking (src.optimization)
  8 & 8b. Dashboard data export (src.dashboard_export)

SYNTHETIC - pipeline test, not a real finding.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
import yaml

from src.generate_synthetic import generate_synthetic_dataset_v2
from src.constraints import apply_hard_constraints
from src.ahp import AHPScorer
from src.ml_model import run_step3_ml_only, run_step4_ml_ahp
from src.evaluation import run_benchmark_comparison, run_scenario_comparison
from src.agreement import run_agreement_map
from src.optimization import run_optimization_ranking
from src.dashboard_export import export_dashboard_data


def load_config(config_path: Path) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_all(config_path: Path, run_scenarios: bool = True) -> float:
    t0 = time.perf_counter()
    root = Path(__file__).resolve().parent.parent
    config = load_config(config_path)

    print("=" * 70)
    print("STAGE 1b END-TO-END PIPELINE RUN (SYNTHETIC - pipeline test)")
    print("=" * 70)

    # Step 0: Synthetic v2 data
    df_raw = generate_synthetic_dataset_v2(config=config)
    raw_out = root / config["paths"]["synthetic_v2_csv"]
    raw_out.parent.mkdir(parents=True, exist_ok=True)
    df_raw.to_csv(raw_out, index=False)
    print(f"[Step 0] Generated {len(df_raw)} synthetic v2 rows -> {raw_out.name}")

    # Step 1: Hard constraints
    df_cand, df_funnel = apply_hard_constraints(df_raw, config=config)
    cand_out = root / config["paths"]["candidates_filtered_csv"]
    funnel_out = root / config["paths"]["constraint_funnel_csv"]
    cand_out.parent.mkdir(parents=True, exist_ok=True)
    funnel_out.parent.mkdir(parents=True, exist_ok=True)
    df_cand.to_csv(cand_out, index=False)
    df_funnel.to_csv(funnel_out, index=False)
    print(f"[Step 1] Passed constraints: {len(df_cand)}/{len(df_raw)} -> {cand_out.name}")

    # Step 2: AHP scoring
    scorer = AHPScorer(config=config)
    df_cand["ahp_score"] = scorer.score(df_cand)
    ahp_out = root / config["paths"]["candidates_ahp_csv"]
    df_cand.to_csv(ahp_out, index=False)
    print(f"[Step 2] AHP CR={scorer.cr:.4f} (< {scorer.max_cr}) -> {ahp_out.name}")

    # Step 3 & Step 4: Spatial block CV (ML-only + ML+AHP)
    run_step3_ml_only(config=config)
    run_step4_ml_ahp(config=config)

    # Step 5 & Step 5b: Comparison & scenario sensitivity
    run_benchmark_comparison(config=config)
    if run_scenarios:
        run_scenario_comparison(config=config)

    # Step 6 & Step 6b: Agreement map + equal-size comparison
    run_agreement_map(config=config)

    # Step 7: Multi-objective optimization ranking
    run_optimization_ranking(config=config)

    # Step 8 & 8b: Dashboard export
    export_dashboard_data(config=config)

    elapsed = time.perf_counter() - t0
    print("\n" + "=" * 70)
    print(f"PIPELINE COMPLETE in {elapsed:.2f}s (SYNTHETIC - pipeline test)")
    print("=" * 70)
    return elapsed


def main():
    parser = argparse.ArgumentParser(description="Run full Stage 1b pipeline end-to-end.")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--skip-scenarios", action="store_true", help="Skip Step 5b scenario comparison")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = root / cfg_path
    run_all(cfg_path, run_scenarios=not args.skip_scenarios)


if __name__ == "__main__":
    main()
