"""Per-move feature extraction from parsed PGN data.

For each game, computes MoveRecords containing:
  - time_spent (seconds) computed from clock readings + increment
  - wp_loss (win-probability loss) computed from eval changes
  - game_phase based on move number
  - elo_band based on player rating
  - tc_category from the TimeControl header
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from src.config import (
    ELO_BANDS,
    EVAL_THRESHOLD_CP,
    MIDDLEGAME_END,
    MIN_REMAINING_TIME_S,
    MIN_TIME_SPENT_S,
    MAX_TIME_SPENT_S,
    OPENING_MOVES,
    WP_COEFFICIENT,
)
from src.pgn_parser import HalfMove, parse_headers, parse_movetext
from src.time_control import TimeControl, parse_time_control


@dataclass
class MoveRecord:
    game_id: str
    player: str            # "White" | "Black"
    elo: int
    elo_band: str
    tc_category: str
    move_number: int       # full move number (1-based)
    game_phase: str        # "opening" | "middlegame" | "endgame"
    eval_before_cp: int
    eval_after_cp: int
    wp_loss: float         # win-probability loss (0.0–1.0)
    time_spent: float      # seconds
    clock_remaining: float # seconds remaining after move
    increment: int
    annotation: str        # "Blunder" | "Mistake" | "Inaccuracy" | ""


def _wp(eval_cp: int) -> float:
    """Win probability from centipawn eval (from White's perspective)."""
    return 1.0 / (1.0 + math.exp(-WP_COEFFICIENT * eval_cp))


def _classify_elo(elo: int) -> str:
    """Map an Elo rating to its band label."""
    for lo, hi, label in ELO_BANDS:
        if lo <= elo < hi:
            return label
    return "unknown"


def _classify_phase(move_number: int) -> str:
    """Classify game phase by full move number."""
    if move_number <= OPENING_MOVES:
        return "opening"
    if move_number <= MIDDLEGAME_END:
        return "middlegame"
    return "endgame"


def _make_game_id(headers: Dict[str, str]) -> str:
    """Create a unique game identifier from PGN headers."""
    # Use BroadcastURL + ChapterName for uniqueness
    key = headers.get("BroadcastURL", "") + "|" + headers.get("ChapterName", "")
    if not key.strip("|"):
        # Fallback: hash all headers
        key = str(sorted(headers.items()))
    return hashlib.md5(key.encode()).hexdigest()[:12]


def extract_features(pgn: str) -> Tuple[List[MoveRecord], Dict[str, int]]:
    """Extract per-move features from a PGN string.

    Returns:
      (move_records, stats) where stats contains skip counts for diagnostics.
    """
    stats = {
        "total_moves": 0,
        "skipped_no_eval": 0,
        "skipped_no_clock": 0,
        "skipped_no_elo": 0,
        "skipped_no_tc": 0,
        "skipped_opening": 0,
        "skipped_garbage_time": 0,
        "skipped_time_trouble": 0,
        "skipped_bad_time": 0,
        "skipped_min_time": 0,
        "extracted": 0,
    }

    headers = parse_headers(pgn)
    half_moves = parse_movetext(pgn)

    if not half_moves:
        return [], stats

    # Parse TimeControl
    tc_raw = headers.get("TimeControl", "")
    tc: Optional[TimeControl] = parse_time_control(tc_raw) if tc_raw else None

    # Parse Elo
    white_elo: Optional[int] = None
    black_elo: Optional[int] = None
    try:
        white_elo = int(headers.get("WhiteElo", ""))
    except (ValueError, TypeError):
        pass
    try:
        black_elo = int(headers.get("BlackElo", ""))
    except (ValueError, TypeError):
        pass

    if tc is None:
        stats["skipped_no_tc"] += len(half_moves)
        return [], stats

    game_id = _make_game_id(headers)
    increment = tc.increment_seconds
    initial_time = tc.initial_seconds
    tc_category = tc.category

    records: List[MoveRecord] = []

    # Track previous clock for each side
    prev_white_clock: Optional[float] = float(initial_time)
    prev_black_clock: Optional[float] = float(initial_time)

    # Track eval sequence: eval[i] is eval AFTER half_move[i]
    # eval_before for half_move[i] is eval after half_move[i-1]
    prev_eval_cp: Optional[int] = None

    for i, hm in enumerate(half_moves):
        stats["total_moves"] += 1

        # Determine player info
        if hm.is_white:
            player = "White"
            elo = white_elo
            prev_clock = prev_white_clock
        else:
            player = "Black"
            elo = black_elo
            prev_clock = prev_black_clock

        # --- Required fields check ---
        if hm.eval_cp is None:
            stats["skipped_no_eval"] += 1
            prev_eval_cp = None
            # Invalidate clock tracking too — we can't trust continuity
            if hm.is_white:
                prev_white_clock = None
            else:
                prev_black_clock = None
            continue

        if hm.clock_seconds is None:
            stats["skipped_no_clock"] += 1
            prev_eval_cp = hm.eval_cp
            # Invalidate prev_clock for this side — next move can't compute time_spent
            if hm.is_white:
                prev_white_clock = None
            else:
                prev_black_clock = None
            continue

        if elo is None:
            stats["skipped_no_elo"] += 1
            prev_eval_cp = hm.eval_cp
            continue

        # --- Compute time_spent ---
        if prev_clock is not None:
            time_spent = prev_clock - hm.clock_seconds + increment
        else:
            # No previous clock reference — can't compute time
            # Still update eval and clock tracking for next move
            if hm.is_white:
                prev_white_clock = hm.clock_seconds
            else:
                prev_black_clock = hm.clock_seconds
            prev_eval_cp = hm.eval_cp
            stats["skipped_bad_time"] += 1
            continue

        # Clamp negative time_spent to 0 (broadcast lag / increment timing artifact)
        # This happens when DGT boards add increment before relaying the move
        if time_spent < 0:
            time_spent = 0.0

        # Update clock tracking for next move
        if hm.is_white:
            prev_white_clock = hm.clock_seconds
        else:
            prev_black_clock = hm.clock_seconds

        # --- Compute wp_loss ---
        if prev_eval_cp is None:
            # No eval before this move (first move or after a gap)
            prev_eval_cp = hm.eval_cp
            stats["skipped_no_eval"] += 1
            continue

        eval_before = prev_eval_cp
        eval_after = hm.eval_cp

        if hm.is_white:
            # White's perspective evals are already from White's POV
            wp_before = _wp(eval_before)
            wp_after = _wp(eval_after)
        else:
            # Flip for Black: Black's advantage = negative eval
            wp_before = _wp(-eval_before)
            wp_after = _wp(-eval_after)

        wp_loss = wp_before - wp_after

        # Update prev_eval for next iteration
        prev_eval_cp = hm.eval_cp

        # --- Apply filters ---
        # Skip opening moves
        if hm.move_number <= OPENING_MOVES:
            stats["skipped_opening"] += 1
            continue

        # Skip garbage time (position already decided)
        if abs(eval_before) > EVAL_THRESHOLD_CP:
            stats["skipped_garbage_time"] += 1
            continue

        # Skip time trouble
        if hm.clock_seconds < MIN_REMAINING_TIME_S:
            stats["skipped_time_trouble"] += 1
            continue

        # Skip invalid time_spent
        if math.isnan(time_spent) or time_spent < 0:
            stats["skipped_bad_time"] += 1
            continue

        if time_spent > MAX_TIME_SPENT_S:
            stats["skipped_bad_time"] += 1
            continue

        # --- Build record ---
        phase = _classify_phase(hm.move_number)
        elo_band = _classify_elo(elo)

        records.append(MoveRecord(
            game_id=game_id,
            player=player,
            elo=elo,
            elo_band=elo_band,
            tc_category=tc_category,
            move_number=hm.move_number,
            game_phase=phase,
            eval_before_cp=eval_before,
            eval_after_cp=eval_after,
            wp_loss=wp_loss,
            time_spent=time_spent,
            clock_remaining=hm.clock_seconds,
            increment=increment,
            annotation=hm.annotation,
        ))
        stats["extracted"] += 1

    return records, stats
