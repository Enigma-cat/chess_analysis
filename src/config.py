"""Configuration constants for the chess move time vs. quality analysis."""

from pathlib import Path
from typing import List, Tuple

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "lichess_data" / "broadcast_games"
OUTPUT_DIR = PROJECT_ROOT / "output"
PARQUET_DIR = OUTPUT_DIR / "parquet"
FIGURES_DIR = OUTPUT_DIR / "figures"
TABLES_DIR = OUTPUT_DIR / "tables"

# ---------------------------------------------------------------------------
# Elo bands  (low_inclusive, high_exclusive, label)
# ---------------------------------------------------------------------------
ELO_BANDS: List[Tuple[int, int, str]] = [
    (0, 1600, "<1600"),
    (1600, 2000, "1600-1999"),
    (2000, 2200, "2000-2199"),
    (2200, 2400, "2200-2399"),
    (2400, 2600, "2400-2599"),
    (2600, 9999, "2600+"),
]

# ---------------------------------------------------------------------------
# Game phase thresholds (full move numbers, 1-based)
# ---------------------------------------------------------------------------
OPENING_MOVES = 10       # moves 1-10 excluded from analysis
MIDDLEGAME_END = 40      # moves 11-40 = middlegame, 41+ = endgame

# ---------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------
EVAL_THRESHOLD_CP = 300         # skip moves where |eval_before| > this
MIN_REMAINING_TIME_S = 30       # skip moves in extreme time trouble
MAX_TIME_SPENT_S = 3600         # skip moves with time_spent > 1 hour (data error)
MIN_TIME_SPENT_S = 0.1          # skip moves with essentially zero think time

# ---------------------------------------------------------------------------
# Win-probability formula (Lichess)
#   wp(cp) = 1 / (1 + exp(-k * cp))
# ---------------------------------------------------------------------------
WP_COEFFICIENT = 0.00368208

# ---------------------------------------------------------------------------
# Mate evaluation conversion
#   #N  →  (10000 - N * 100)   centipawns
#   #-N → -(10000 - N * 100)   centipawns
# ---------------------------------------------------------------------------
MATE_CP_BASE = 10000
MATE_CP_STEP = 100

# ---------------------------------------------------------------------------
# Time-control categories (by effective initial time in minutes)
#   effective_initial = initial_seconds + 40 * increment_seconds
# ---------------------------------------------------------------------------
TC_CLASSICAL_MIN_S = 3600    # ≥ 60 min
TC_RAPID_MIN_S = 900         # ≥ 15 min
TC_BLITZ_MIN_S = 180         # ≥ 3 min
# < 3 min = bullet

TC_CATEGORIES = ["classical", "rapid", "blitz", "bullet", "unknown"]

# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------
FIGURE_DPI = 300
FIGURE_FORMATS = ["png", "pdf"]
SEABORN_STYLE = "whitegrid"
FONT_SCALE = 1.3
