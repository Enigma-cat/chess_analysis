"""PGN parser for Lichess broadcast game data.

Extracts headers and annotated movetext from PGN strings embedded in JSONL.
Handles the specific Lichess format including:
  - Split comment blocks: { [%eval X] } { Mistake. ... } { [%clk Y] }
  - Mate evaluations: [%eval #4], [%eval #-2]
  - Quality annotations: ?, ??, ?!, !?, !
  - Verbal comments: { Blunder. ... was best. }
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from src.config import MATE_CP_BASE, MATE_CP_STEP


@dataclass
class HalfMove:
    move_number: int
    is_white: bool
    san: str
    eval_cp: Optional[int] = None       # centipawns (positive = White advantage)
    clock_seconds: Optional[float] = None  # remaining time after this move
    annotation: str = ""                 # "Blunder" | "Mistake" | "Inaccuracy" | ""


def parse_headers(pgn: str) -> Dict[str, str]:
    """Extract PGN header key-value pairs from a PGN string.

    Handles escaped quotes within values (the JSON layer already unescapes
    the outer quotes, so we see [Key "Value"] directly in the PGN text).
    """
    headers: Dict[str, str] = {}
    for m in re.finditer(r'\[(\w+)\s+"([^"]*)"\]', pgn):
        headers[m.group(1)] = m.group(2)
    return headers


def _eval_to_cp(eval_str: str) -> Optional[int]:
    """Convert an eval annotation value to centipawns.

    Handles:
      "0.23"   → 23
      "-1.49"  → -149
      "#4"     → 9600  (mate in 4 for the side to move)
      "#-2"    → -9800 (opponent mates in 2)
    """
    if not eval_str:
        return None

    # Mate
    m = re.match(r"^#(-?\d+)$", eval_str)
    if m:
        mate_n = int(m.group(1))
        if mate_n > 0:
            return MATE_CP_BASE - mate_n * MATE_CP_STEP
        else:
            return -(MATE_CP_BASE - abs(mate_n) * MATE_CP_STEP)

    # Centipawns (pawns in PGN, convert to cp)
    try:
        return int(round(float(eval_str) * 100))
    except ValueError:
        return None


def _parse_clock(clk_str: str) -> Optional[float]:
    """Parse a clock string like '1:30:51' or '0:15:08' or '0:09:56' to seconds."""
    if not clk_str:
        return None

    # H:MM:SS format
    m = re.match(r"^(\d+):(\d\d):(\d\d)$", clk_str)
    if m:
        return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))

    # M:SS format
    m = re.match(r"^(\d+):(\d\d)$", clk_str)
    if m:
        return int(m.group(1)) * 60 + int(m.group(2))

    return None


def _classify_annotation(text: str) -> str:
    """Extract the quality annotation from comment text.

    Returns "Blunder", "Mistake", "Inaccuracy", or "".
    """
    if "Blunder" in text:
        return "Blunder"
    if "Mistake" in text:
        return "Mistake"
    if "Inaccuracy" in text:
        return "Inaccuracy"
    return ""


def parse_movetext(pgn: str) -> List[HalfMove]:
    """Parse the movetext portion of a PGN string into a list of HalfMoves.

    The PGN string contains headers followed by a blank line then movetext.
    The movetext uses the format:
        1. e4 { [%eval 0.21] [%clk 1:40:41] } 1... e6 { [%eval 0.13] [%clk 1:40:54] }

    Comment blocks may be split:
        25. Bc1? { [%eval -1.49] } { Mistake. g4 was best. } { [%clk 0:09:46] }
    """
    # Split headers from movetext at the first double newline
    parts = pgn.split("\n\n", 1)
    if len(parts) < 2:
        return []

    movetext = parts[1].strip()
    if not movetext:
        return []

    half_moves: List[HalfMove] = []

    # Tokenize: find all half-move units.
    # Pattern: move_number + "." (white) or "..." (black), then SAN,
    #          then everything up to the next move number or result.
    # We use a different approach: split into tokens by move indicators.

    # Remove result at the end
    movetext = re.sub(r"\s*(1-0|0-1|1/2-1/2|\*)\s*$", "", movetext)

    # Find all half-moves using regex
    # Pattern: optional move_number + "." or "..." + SAN + optional annotations
    # This regex captures each half-move as a chunk
    pattern = re.compile(
        r"(?:(\d+)\.+(?=\s))?"     # optional move number + dots
        r"\s*"
        r"([A-Za-z]\w*[\w+#@-]*"   # SAN start: letter followed by word chars
        r"|O-O(?:-O)?"             # castling
        r"|0-0(?:-0)?"             # castling numeric
        r")"
        r"([?!]*)"                 # optional ?/! suffix
        r"((?:\s*\{[^}]*\})*)"     # comment blocks (one or more)
        ,
        re.DOTALL,
    )

    current_move_number = 0
    is_white_turn = True

    for m in pattern.finditer(movetext):
        move_num_str = m.group(1)
        san = m.group(2)
        quality_suffix = m.group(3)
        comments = m.group(4)

        if not san or not re.match(r"^[A-Za-zKQRBNO0-]", san):
            continue

        # Track move number
        if move_num_str is not None:
            current_move_number = int(move_num_str)
            is_white_turn = True

        # Parse annotations from comments
        eval_cp = None
        clock_seconds = None
        annotation = ""

        # Extract eval
        eval_match = re.search(r"\[%eval\s+(-?\d+\.?\d*|#-?\d+)\]", comments)
        if eval_match:
            eval_cp = _eval_to_cp(eval_match.group(1))

        # Extract clock
        clk_match = re.search(r"\[%clk\s+([^\]]+)\]", comments)
        if clk_match:
            clock_seconds = _parse_clock(clk_match.group(1).strip())

        # Extract annotation from comment text
        annotation = _classify_annotation(comments)

        # Also check quality suffix on SAN (?! ?? etc.)
        if not annotation:
            if "??" in quality_suffix:
                annotation = "Blunder"
            elif "?" in quality_suffix and "!" not in quality_suffix:
                annotation = "Mistake"
            elif "?!" in quality_suffix:
                annotation = "Inaccuracy"

        half_moves.append(HalfMove(
            move_number=current_move_number,
            is_white=is_white_turn,
            san=san,
            eval_cp=eval_cp,
            clock_seconds=clock_seconds,
            annotation=annotation,
        ))

        # Alternate turns
        if is_white_turn:
            is_white_turn = False
        else:
            current_move_number += 1
            is_white_turn = True

    return half_moves
