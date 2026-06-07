"""Statistical analysis: correlation tests and regression models.

Primary research question: does more thinking time correlate with better
move quality (lower wp_loss), controlling for confounders?

Analyses:
  1. Spearman correlation between log(time_spent) and wp_loss, stratified
  2. OLS regression: wp_loss ~ log(time_spent) + elo + tc_category + phase
  3. Diminishing returns: quadratic term test
  4. Interaction model: log(time_spent) × elo_band
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf

logger = logging.getLogger(__name__)


def spearman_by_group(
    df: pd.DataFrame,
    x_col: str = "mean_log_time",
    y_col: str = "mean_wp_loss",
    group_cols: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Compute Spearman correlation between x and y, optionally within groups.

    Returns a DataFrame with columns: group_cols..., rho, p_value, n.
    """
    if group_cols is None:
        group_cols = []

    results = []

    if not group_cols:
        rho, p = stats.spearmanr(df[x_col], df[y_col], nan_policy="omit")
        results.append({
            "group": "all",
            "rho": rho,
            "p_value": p,
            "n": len(df.dropna(subset=[x_col, y_col])),
        })
    else:
        grouped = df.groupby(group_cols)
        for name, group in grouped:
            if len(group.dropna(subset=[x_col, y_col])) < 10:
                continue
            rho, p = stats.spearmanr(
                group[x_col], group[y_col], nan_policy="omit"
            )
            label = name if isinstance(name, tuple) else (name,)
            result = dict(zip(group_cols, label))
            result["rho"] = rho
            result["p_value"] = p
            result["n"] = len(group.dropna(subset=[x_col, y_col]))
            results.append(result)

    return pd.DataFrame(results)


def ols_regression(agg_df: pd.DataFrame) -> Dict[str, object]:
    """Fit OLS regression on aggregated per-player-per-game data.

    Model: mean_wp_loss ~ mean_log_time + elo + C(tc_category)
    Uses the aggregated dataset for valid inference.
    """
    df = agg_df.dropna(subset=["mean_wp_loss", "mean_log_time", "elo"]).copy()

    if len(df) < 50:
        logger.warning("Too few observations for regression")
        return {}

    model = smf.ols(
        "mean_wp_loss ~ mean_log_time + elo + C(tc_category)",
        data=df,
    ).fit()

    return {
        "model": model,
        "summary": model.summary().as_text(),
        "rsquared": model.rsquared,
        "rsquared_adj": model.rsquared_adj,
        "params": model.params.to_dict(),
        "pvalues": model.pvalues.to_dict(),
        "n_obs": int(model.nobs),
    }


def ols_regression_controlled(agg_df: pd.DataFrame) -> Dict[str, object]:
    """Fit OLS regression controlling for position difficulty.

    Model: mean_wp_loss ~ mean_log_time + mean_abs_eval_before + std_eval_before
                          + mean_move_number + elo + C(tc_category)

    Position difficulty proxies:
      - mean_abs_eval_before: how lopsided positions were
      - std_eval_before: eval volatility (higher = more complex/tactical positions)
      - mean_move_number: game depth (later moves tend to be more complex)
    """
    df = agg_df.dropna(
        subset=["mean_wp_loss", "mean_log_time", "elo", "mean_abs_eval_before",
                 "std_eval_before", "mean_move_number"]
    ).copy()

    if len(df) < 50:
        logger.warning("Too few observations for controlled regression")
        return {}

    model = smf.ols(
        "mean_wp_loss ~ mean_log_time + mean_abs_eval_before + std_eval_before"
        " + mean_move_number + elo + C(tc_category)",
        data=df,
    ).fit()

    return {
        "model": model,
        "summary": model.summary().as_text(),
        "rsquared": model.rsquared,
        "rsquared_adj": model.rsquared_adj,
        "params": model.params.to_dict(),
        "pvalues": model.pvalues.to_dict(),
        "n_obs": int(model.nobs),
    }


def diminishing_returns_test(agg_df: pd.DataFrame, controlled: bool = False) -> Dict[str, object]:
    """Test for diminishing returns by adding a quadratic term.

    Uncontrolled: mean_wp_loss ~ mean_log_time + I(mean_log_time**2) + elo + C(tc_category)
    Controlled:   adds mean_abs_eval_before + std_eval_before + mean_move_number
    """
    subset_cols = ["mean_wp_loss", "mean_log_time", "elo"]
    if controlled:
        subset_cols += ["mean_abs_eval_before", "std_eval_before", "mean_move_number"]
    df = agg_df.dropna(subset=subset_cols).copy()

    if len(df) < 50:
        return {}

    difficulty_terms = " + mean_abs_eval_before + std_eval_before + mean_move_number" if controlled else ""
    formula = f"mean_wp_loss ~ mean_log_time + I(mean_log_time**2) + elo + C(tc_category){difficulty_terms}"
    model = smf.ols(formula, data=df).fit()

    quad_coef = model.params.get("I(mean_log_time ** 2)", None)
    quad_pval = model.pvalues.get("I(mean_log_time ** 2)", None)

    return {
        "model": model,
        "summary": model.summary().as_text(),
        "rsquared": model.rsquared,
        "quadratic_coef": quad_coef,
        "quadratic_pvalue": quad_pval,
        "diminishing_returns": quad_pval is not None and quad_pval < 0.05 and quad_coef is not None and quad_coef > 0,
        "n_obs": int(model.nobs),
    }


def interaction_model(agg_df: pd.DataFrame, controlled: bool = False) -> Dict[str, object]:
    """Test whether the time-quality slope differs by Elo band.

    Uncontrolled: mean_wp_loss ~ mean_log_time * C(elo_band) + elo + C(tc_category)
    Controlled:   adds mean_abs_eval_before + std_eval_before + mean_move_number
    """
    subset_cols = ["mean_wp_loss", "mean_log_time", "elo"]
    if controlled:
        subset_cols += ["mean_abs_eval_before", "std_eval_before", "mean_move_number"]
    df = agg_df.dropna(subset=subset_cols).copy()

    # Filter out tiny groups
    band_counts = df["elo_band"].value_counts()
    valid_bands = band_counts[band_counts >= 30].index.tolist()
    df = df[df["elo_band"].isin(valid_bands)].copy()

    if len(df) < 100:
        return {}

    difficulty_terms = " + mean_abs_eval_before + std_eval_before + mean_move_number" if controlled else ""
    formula = f"mean_wp_loss ~ mean_log_time * C(elo_band) + elo + C(tc_category){difficulty_terms}"
    model = smf.ols(formula, data=df).fit()

    # Extract interaction p-values
    interaction_terms = {
        k: v for k, v in model.pvalues.items()
        if "mean_log_time:C(elo_band)" in k
    }

    return {
        "model": model,
        "summary": model.summary().as_text(),
        "rsquared": model.rsquared,
        "interaction_pvalues": interaction_terms,
        "n_obs": int(model.nobs),
    }


def per_move_regression(move_df: pd.DataFrame) -> Dict[str, object]:
    """Per-move OLS regression with clustered standard errors.

    This is the key analysis: regression at the individual move level, where
    position difficulty can be controlled directly (abs_eval_before per move),
    with standard errors clustered by game to account for within-game correlation.

    Model: wp_loss ~ log_time_spent + abs_eval_before + elo + move_number
                        + C(tc_category) + C(game_phase)

    Clustered SEs by game_id correct for non-independence of moves within a game.
    """
    df = move_df.copy()

    # Pre-compute needed columns
    df["log_time_spent"] = np.log(df["time_spent"].clip(lower=0.1))
    df["abs_eval_before"] = df["eval_before_cp"].abs()

    # Drop rows with missing values in required columns
    required = ["wp_loss", "log_time_spent", "abs_eval_before", "elo",
                "move_number", "tc_category", "game_phase", "game_id"]
    df = df.dropna(subset=required).copy()

    if len(df) < 100:
        logger.warning("Too few moves for per-move regression")
        return {}

    logger.info(f"Per-move regression: {len(df):,} moves from {df['game_id'].nunique():,} games")

    formula = (
        "wp_loss ~ log_time_spent + abs_eval_before + elo + move_number"
        " + C(tc_category) + C(game_phase)"
    )
    model = smf.ols(formula, data=df).fit(cov_type="cluster", cov_kwds={"groups": df["game_id"]})

    return {
        "model": model,
        "summary": model.summary().as_text(),
        "rsquared": model.rsquared,
        "rsquared_adj": model.rsquared_adj,
        "params": model.params.to_dict(),
        "pvalues": model.pvalues.to_dict(),
        "n_obs": int(model.nobs),
        "n_clusters": int(df["game_id"].nunique()),
    }


def per_move_regression_by_elo(move_df: pd.DataFrame) -> List[Dict[str, object]]:
    """Per-move regression with clustered SEs, run separately per Elo band.

    This reveals whether the time-quality relationship differs by player
    strength at the per-move level — the most granular and reliable test.
    """
    df = move_df.copy()
    df["log_time_spent"] = np.log(df["time_spent"].clip(lower=0.1))
    df["abs_eval_before"] = df["eval_before_cp"].abs()

    required = ["wp_loss", "log_time_spent", "abs_eval_before", "elo",
                "move_number", "tc_category", "game_phase", "game_id", "elo_band"]

    results = []
    for band in sorted(df["elo_band"].unique()):
        band_df = df[df["elo_band"] == band].dropna(subset=required).copy()

        if len(band_df) < 100 or band_df["game_id"].nunique() < 20:
            results.append({
                "elo_band": band,
                "n_moves": len(band_df),
                "n_games": band_df["game_id"].nunique(),
                "log_time_coef": None,
                "log_time_pvalue": None,
                "rsquared": None,
            })
            continue

        formula = (
            "wp_loss ~ log_time_spent + abs_eval_before + elo + move_number"
            " + C(tc_category) + C(game_phase)"
        )
        model = smf.ols(formula, data=band_df).fit(
            cov_type="cluster", cov_kwds={"groups": band_df["game_id"]}
        )

        results.append({
            "elo_band": band,
            "n_moves": len(band_df),
            "n_games": band_df["game_id"].nunique(),
            "log_time_coef": model.params.get("log_time_spent", None),
            "log_time_pvalue": model.pvalues.get("log_time_spent", None),
            "abs_eval_coef": model.params.get("abs_eval_before", None),
            "abs_eval_pvalue": model.pvalues.get("abs_eval_before", None),
            "elo_coef": model.params.get("elo", None),
            "elo_pvalue": model.pvalues.get("elo", None),
            "rsquared": model.rsquared,
            "rsquared_adj": model.rsquared_adj,
        })

    return results


def run_all_analyses(agg_df: pd.DataFrame, move_df: Optional[pd.DataFrame] = None) -> Dict[str, object]:
    """Run the full suite of statistical analyses.

    Returns a dict of results suitable for saving and passing to visualization.
    Includes both uncontrolled and difficulty-controlled models.
    """
    results = {}

    # 1. Overall Spearman correlation
    results["spearman_overall"] = spearman_by_group(agg_df).to_dict("records")

    # 2. Spearman by Elo band
    results["spearman_by_elo"] = spearman_by_group(
        agg_df, group_cols=["elo_band"]
    ).to_dict("records")

    # 3. Spearman by TC category
    results["spearman_by_tc"] = spearman_by_group(
        agg_df, group_cols=["tc_category"]
    ).to_dict("records")

    # 4. OLS regression (uncontrolled — shows the confound)
    results["ols"] = ols_regression(agg_df)

    # 5. OLS regression (controlled for position difficulty)
    results["ols_controlled"] = ols_regression_controlled(agg_df)

    # 6. Diminishing returns (uncontrolled)
    results["diminishing_returns"] = diminishing_returns_test(agg_df)

    # 7. Diminishing returns (controlled)
    results["diminishing_returns_controlled"] = diminishing_returns_test(agg_df, controlled=True)

    # 8. Interaction model (uncontrolled)
    results["interaction"] = interaction_model(agg_df)

    # 9. Interaction model (controlled)
    results["interaction_controlled"] = interaction_model(agg_df, controlled=True)

    # 10-11. Per-move regressions (if move_df provided)
    if move_df is not None:
        logger.info("Running per-move regression with clustered SEs...")
        results["per_move"] = per_move_regression(move_df)
        logger.info("Running per-move regression by Elo band...")
        results["per_move_by_elo"] = per_move_regression_by_elo(move_df)

    return results
