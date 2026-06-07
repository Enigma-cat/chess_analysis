"""Per-player-per-game aggregation for statistical independence.

Moves within a single game are not independent observations. This module
aggregates per-move data to per-player-per-game means so that statistical
tests (correlation, regression) are valid.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def aggregate_per_player_game(move_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-move data to per-player-per-game means.

    For each (game_id, player) pair, computes:
      - mean_wp_loss: average win-probability loss across qualifying moves
      - mean_log_time: average log(time_spent) across qualifying moves
      - elo, elo_band, tc_category: carried forward from the first row
      - n_moves: number of qualifying moves for this player in this game
      - mean_time_spent: average seconds per move
      - middlegame_wp_loss: average wp_loss in middlegame phase
      - endgame_wp_loss: average wp_loss in endgame phase
      - fraction_blunders: fraction of moves annotated as "Blunder"
      - fraction_mistakes: fraction of moves annotated as "Mistake"
    """
    # Pre-compute log(time_spent)
    df = move_df.copy()
    df["log_time_spent"] = np.log(df["time_spent"].clip(lower=0.1))

    # Phase-specific wp_loss columns
    df["mg_wp_loss"] = np.where(df["game_phase"] == "middlegame", df["wp_loss"], np.nan)
    df["eg_wp_loss"] = np.where(df["game_phase"] == "endgame", df["wp_loss"], np.nan)

    # Position difficulty proxies:
    # - mean_abs_eval_before: average absolute eval (how lopsided positions were)
    # - std_eval_before: standard deviation of eval (how volatile/complex positions were)
    # - mean_move_number: average depth into the game (later = more complex endgames)
    df["abs_eval_before"] = df["eval_before_cp"].abs()

    # Annotation indicators
    df["is_blunder"] = (df["annotation"] == "Blunder").astype(int)
    df["is_mistake"] = (df["annotation"] == "Mistake").astype(int)

    agg_df = df.groupby(["game_id", "player"]).agg(
        mean_wp_loss=("wp_loss", "mean"),
        mean_log_time=("log_time_spent", "mean"),
        mean_time_spent=("time_spent", "mean"),
        mean_abs_eval_before=("abs_eval_before", "mean"),
        std_eval_before=("eval_before_cp", "std"),
        mean_move_number=("move_number", "mean"),
        elo=("elo", "first"),
        elo_band=("elo_band", "first"),
        tc_category=("tc_category", "first"),
        n_moves=("wp_loss", "count"),
        mg_mean_wp_loss=("mg_wp_loss", "mean"),
        eg_mean_wp_loss=("eg_wp_loss", "mean"),
        fraction_blunders=("is_blunder", "mean"),
        fraction_mistakes=("is_mistake", "mean"),
    ).reset_index()

    # Drop rows with too few moves (< 5 qualifying moves)
    agg_df = agg_df[agg_df["n_moves"] >= 5].copy()

    return agg_df
