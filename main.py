"""CLI entry point for the chess move time vs. quality analysis.

Usage examples:
    python main.py --files 2026-*              # Analyze 2026 data only
    python main.py --files 2025-* 2026-*       # Analyze 2025-2026
    python main.py --files *                   # Analyze all data
    python main.py --files 2026-* --force      # Re-extract even if Parquet exists
    python main.py --files 2026-* --skip-extract  # Use cached Parquet
    python main.py --files * --tc classical --min-elo 1800
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from src.config import FIGURES_DIR, PARQUET_DIR, TABLES_DIR
from src.pipeline import run_extraction, load_parquet, select_files
from src.aggregation import aggregate_per_player_game
from src.statistics import spearman_by_group, ols_regression, diminishing_returns_test, interaction_model, run_all_analyses
from src.visualization import generate_all_plots

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze correlation between thinking time and move quality in chess",
    )
    parser.add_argument(
        "--files",
        nargs="+",
        required=True,
        help='Glob patterns for data files (e.g., "2026-*" "2025-*" or "*")',
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-extract Parquet from JSONL even if cached",
    )
    parser.add_argument(
        "--skip-extract",
        action="store_true",
        help="Skip extraction, use existing Parquet files",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory (default: output/)",
    )
    parser.add_argument(
        "--min-elo",
        type=int,
        default=0,
        help="Minimum Elo rating filter (default: 0)",
    )
    parser.add_argument(
        "--tc",
        type=str,
        default=None,
        choices=["classical", "rapid", "blitz", "bullet"],
        help="Filter to a specific time control category",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Determine output dirs
    parquet_dir = PARQUET_DIR
    figures_dir = FIGURES_DIR
    tables_dir = TABLES_DIR
    if args.output_dir:
        out = Path(args.output_dir)
        parquet_dir = out / "parquet"
        figures_dir = out / "figures"
        tables_dir = out / "tables"

    # --- Step 1: Extract (or load cached) ---
    if args.skip_extract:
        logger.info("Skipping extraction, loading cached Parquet...")
        # Load parquets that match the file patterns
        selected = select_files(args.files)
        parquet_paths = []
        for f in selected:
            p = parquet_dir / f"moves_{f.stem.replace('lichess_broadcast_', '')}.parquet"
            if p.exists():
                parquet_paths.append(p)
        if not parquet_paths:
            # Fall back to loading all available
            move_df = load_parquet()
        else:
            move_df = load_parquet(parquet_paths)
    else:
        parquet_paths = run_extraction(args.files, force=args.force)
        move_df = load_parquet(parquet_paths)

    logger.info(f"Loaded {len(move_df):,} move records")

    # --- Step 2: Apply filters ---
    if args.min_elo > 0:
        move_df = move_df[move_df["elo"] >= args.min_elo]
        logger.info(f"After Elo filter (≥{args.min_elo}): {len(move_df):,} moves")

    if args.tc:
        move_df = move_df[move_df["tc_category"] == args.tc]
        logger.info(f"After TC filter ({args.tc}): {len(move_df):,} moves")

    if len(move_df) == 0:
        logger.error("No data remaining after filters. Exiting.")
        sys.exit(1)

    # --- Step 3: Aggregate ---
    logger.info("Aggregating to per-player-per-game means...")
    agg_df = aggregate_per_player_game(move_df)
    logger.info(f"Aggregated to {len(agg_df):,} player-game records")

    # --- Step 4: Statistical analysis ---
    logger.info("Running statistical analyses...")
    results = run_all_analyses(agg_df, move_df=move_df)

    # Print key results
    print("\n" + "=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)

    print("\n--- Spearman Correlations (overall) ---")
    for r in results.get("spearman_overall", []):
        print(f"  rho = {r['rho']:.4f}, p = {r['p_value']:.2e}, n = {r['n']}")

    print("\n--- Spearman Correlations by Elo Band ---")
    for r in results.get("spearman_by_elo", []):
        print(f"  {r.get('elo_band', '?'):>12s}: rho = {r['rho']:.4f}, p = {r['p_value']:.2e}, n = {r['n']}")

    print("\n--- Spearman Correlations by TC Category ---")
    for r in results.get("spearman_by_tc", []):
        print(f"  {r.get('tc_category', '?'):>12s}: rho = {r['rho']:.4f}, p = {r['p_value']:.2e}, n = {r['n']}")

    ols = results.get("ols", {})
    if ols:
        print("\n--- OLS Regression (UNCONTROLLED) ---")
        print(f"  R-sq = {ols.get('rsquared', 0):.4f}, adj R-sq = {ols.get('rsquared_adj', 0):.4f}, n = {ols.get('n_obs', 0)}")
        for k, v in ols.get("params", {}).items():
            pv = ols.get("pvalues", {}).get(k, float("nan"))
            print(f"  {k:>30s}: coef = {v:+.6f}, p = {pv:.2e}")

    ols_c = results.get("ols_controlled", {})
    if ols_c:
        print("\n--- OLS Regression (CONTROLLED for position difficulty) ---")
        print(f"  R-sq = {ols_c.get('rsquared', 0):.4f}, adj R-sq = {ols_c.get('rsquared_adj', 0):.4f}, n = {ols_c.get('n_obs', 0)}")
        for k, v in ols_c.get("params", {}).items():
            pv = ols_c.get("pvalues", {}).get(k, float("nan"))
            sig = " *" if pv < 0.05 else " **" if pv < 0.01 else ""
            print(f"  {k:>35s}: coef = {v:+.6f}, p = {pv:.2e}{sig}")
        # Highlight the key comparison
        unctrl_time = ols.get("params", {}).get("mean_log_time", None)
        ctrl_time = ols_c.get("params", {}).get("mean_log_time", None)
        if unctrl_time is not None and ctrl_time is not None:
            print(f"\n  >> mean_log_time coef: {unctrl_time:+.6f} (uncontrolled) -> {ctrl_time:+.6f} (controlled)")
            if unctrl_time > 0 and ctrl_time < 0:
                print(f"  >> SIGN FLIP: confound removed! Thinking time now predicts BETTER moves.")

    dr = results.get("diminishing_returns", {})
    if dr:
        print("\n--- Diminishing Returns Test (uncontrolled) ---")
        print(f"  Quadratic coef = {dr.get('quadratic_coef', 'N/A')}")
        print(f"  Quadratic p-value = {dr.get('quadratic_pvalue', 'N/A')}")
        print(f"  Diminishing returns detected: {dr.get('diminishing_returns', False)}")

    dr_c = results.get("diminishing_returns_controlled", {})
    if dr_c:
        print("\n--- Diminishing Returns Test (controlled) ---")
        print(f"  Quadratic coef = {dr_c.get('quadratic_coef', 'N/A')}")
        print(f"  Quadratic p-value = {dr_c.get('quadratic_pvalue', 'N/A')}")
        print(f"  Diminishing returns detected: {dr_c.get('diminishing_returns', False)}")

    inter = results.get("interaction", {})
    if inter:
        print("\n--- Interaction (log_time x Elo Band, uncontrolled) ---")
        for k, v in inter.get("interaction_pvalues", {}).items():
            print(f"  {k}: p = {v:.2e}")

    inter_c = results.get("interaction_controlled", {})
    if inter_c:
        print("\n--- Interaction (log_time x Elo Band, controlled) ---")
        for k, v in inter_c.get("interaction_pvalues", {}).items():
            sig = " *" if v < 0.05 else " **" if v < 0.01 else ""
            print(f"  {k}: p = {v:.2e}{sig}")

    # --- Per-move regression results ---
    pm = results.get("per_move", {})
    if pm:
        print("\n" + "=" * 70)
        print("PER-MOVE REGRESSION (clustered SEs by game)")
        print("=" * 70)
        print(f"  n_moves = {pm.get('n_obs', 0):,}, n_games = {pm.get('n_clusters', 0):,}")
        print(f"  R-sq = {pm.get('rsquared', 0):.4f}, adj R-sq = {pm.get('rsquared_adj', 0):.4f}")
        print()
        for k, v in pm.get("params", {}).items():
            pv = pm.get("pvalues", {}).get(k, float("nan"))
            sig = " ***" if pv < 0.001 else " **" if pv < 0.01 else " *" if pv < 0.05 else ""
            print(f"  {k:>35s}: coef = {v:+.8f}, p = {pv:.2e}{sig}")
        # Highlight key coefficient
        lt_coef = pm.get("params", {}).get("log_time_spent", None)
        lt_p = pm.get("pvalues", {}).get("log_time_spent", None)
        if lt_coef is not None:
            direction = "MORE time -> BETTER moves" if lt_coef < 0 else "MORE time -> WORSE moves (confound?)"
            print(f"\n  >> log_time_spent: {lt_coef:+.8f} (p={lt_p:.2e}) => {direction}")

    pm_elo = results.get("per_move_by_elo", [])
    if pm_elo:
        print("\n--- Per-Move Regression by Elo Band (clustered SEs) ---")
        print(f"  {'Elo Band':>12s}  {'log_time coef':>14s}  {'p-value':>12s}  {'n_moves':>10s}  {'n_games':>10s}  {'R-sq':>8s}")
        print("  " + "-" * 70)
        for r in pm_elo:
            coef = r.get("log_time_coef")
            pval = r.get("log_time_pvalue")
            if coef is not None:
                sig = " ***" if pval and pval < 0.001 else " **" if pval and pval < 0.01 else " *" if pval and pval < 0.05 else ""
                direction = " <- HELPS" if coef < 0 and pval and pval < 0.05 else ""
                print(f"  {r['elo_band']:>12s}  {coef:+14.8f}  {pval:12.2e}  {r['n_moves']:>10,}  {r['n_games']:>10,}  {r.get('rsquared', 0):8.4f}{sig}{direction}")
            else:
                print(f"  {r['elo_band']:>12s}  {'(too few)':>14s}  {'':>12s}  {r['n_moves']:>10,}  {r['n_games']:>10,}")

    # --- Step 5: Visualizations ---
    logger.info("Generating visualizations...")
    generate_all_plots(move_df, figures_dir=figures_dir)

    # --- Step 6: Save tables ---
    tables_dir.mkdir(parents=True, exist_ok=True)

    # Save Spearman by Elo
    spearman_elo = pd.DataFrame(results.get("spearman_by_elo", []))
    if not spearman_elo.empty:
        spearman_elo.to_csv(tables_dir / "spearman_by_elo.csv", index=False)

    # Save Spearman by TC
    spearman_tc = pd.DataFrame(results.get("spearman_by_tc", []))
    if not spearman_tc.empty:
        spearman_tc.to_csv(tables_dir / "spearman_by_tc.csv", index=False)

    # Save aggregated data
    agg_df.to_csv(tables_dir / "aggregated_player_game.csv", index=False)

    # Save regression summaries
    if ols and "summary" in ols:
        with open(tables_dir / "ols_summary_uncontrolled.txt", "w", encoding="utf-8") as f:
            f.write(ols["summary"])

    if ols_c and "summary" in ols_c:
        with open(tables_dir / "ols_summary_controlled.txt", "w", encoding="utf-8") as f:
            f.write(ols_c["summary"])

    if dr and "summary" in dr:
        with open(tables_dir / "diminishing_returns_uncontrolled.txt", "w", encoding="utf-8") as f:
            f.write(dr["summary"])

    if dr_c and "summary" in dr_c:
        with open(tables_dir / "diminishing_returns_controlled.txt", "w", encoding="utf-8") as f:
            f.write(dr_c["summary"])

    # Save per-move regression summary
    if pm and "summary" in pm:
        with open(tables_dir / "per_move_regression_summary.txt", "w", encoding="utf-8") as f:
            f.write(pm["summary"])

    # Save per-move-by-Elo table
    pm_elo_df = pd.DataFrame(results.get("per_move_by_elo", []))
    if not pm_elo_df.empty:
        pm_elo_df.to_csv(tables_dir / "per_move_regression_by_elo.csv", index=False)

    logger.info("Done! Check output/figures/ and output/tables/ for results.")


if __name__ == "__main__":
    main()
