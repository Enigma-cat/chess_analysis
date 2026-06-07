"""TimeControl normalization parser.

Handles the heterogeneous TimeControl formats found in Lichess broadcast PGNs:
  - "90+30"              → 90 min + 30s increment
  - "90 + 30"            → same, with spaces
  - "01:40:30"           → 1h40m initial + 30s increment
  - "90 minutes plus 30 seconds increment"
  - "90 min / 40 + 30 min Rest + 30 sec per move"
  - "40/6000+30:20/3000+30:900+30"  (multi-session)
  - "600+5"              → 600 seconds + 5s increment
  - "600"                → 600 seconds, no increment
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from src.config import (
    TC_BLITZ_MIN_S,
    TC_CLASSICAL_MIN_S,
    TC_RAPID_MIN_S,
)


@dataclass
class TimeControl:
    initial_seconds: int
    increment_seconds: int
    category: str  # "classical" | "rapid" | "blitz" | "bullet" | "unknown"
    raw: str


def classify_tc(initial_seconds: int, increment_seconds: int) -> str:
    """Classify time control using FIDE-style effective initial time.

    effective_initial = initial + 40 × increment  (estimate for a 40-move game)
    """
    effective = initial_seconds + 40 * increment_seconds
    if effective >= TC_CLASSICAL_MIN_S:
        return "classical"
    if effective >= TC_RAPID_MIN_S:
        return "rapid"
    if effective >= TC_BLITZ_MIN_S:
        return "blitz"
    return "bullet"


def _parse_minutes_value(val: int) -> int:
    """Convert a number that could be minutes or seconds to seconds.

    Lichess convention: if ≤ 180, treat as minutes; otherwise seconds.
    Broadcast data also uses minute-style (90+30 = 90 min + 30s inc).
    """
    if val <= 180:
        return val * 60
    return val


def parse_time_control(raw: str) -> Optional[TimeControl]:
    """Parse a TimeControl string into a normalized TimeControl object.

    Returns None if the string cannot be parsed.
    """
    if not raw or not raw.strip():
        return None

    s = raw.strip()

    # 1. Standard numeric: "90+30", "600+5"
    m = re.match(r"^(\d+)\s*\+\s*(\d+)$", s)
    if m:
        initial = _parse_minutes_value(int(m.group(1)))
        inc = int(m.group(2))
        return TimeControl(
            initial_seconds=initial,
            increment_seconds=inc,
            category=classify_tc(initial, inc),
            raw=s,
        )

    # 1b. Shorthand: "90m+30s", "90m+30"
    m = re.match(r"^(\d+)\s*m\s*\+\s*(\d+)\s*s?$", s, re.IGNORECASE)
    if m:
        initial = int(m.group(1)) * 60
        inc = int(m.group(2))
        return TimeControl(
            initial_seconds=initial,
            increment_seconds=inc,
            category=classify_tc(initial, inc),
            raw=s,
        )

    # 1c. Prime notation: "90'+30", "90' + 30''"
    m = re.match(r"^(\d+)'\s*\+\s*(\d+)(?:'')?\s*$", s)
    if m:
        initial = int(m.group(1)) * 60
        inc = int(m.group(2))
        return TimeControl(
            initial_seconds=initial,
            increment_seconds=inc,
            category=classify_tc(initial, inc),
            raw=s,
        )

    # 1d. Prefix notation: "G: 20+5"
    m = re.match(r"^[A-Z]?\s*:\s*(\d+)\+(\d+)$", s)
    if m:
        initial = _parse_minutes_value(int(m.group(1)))
        inc = int(m.group(2))
        return TimeControl(
            initial_seconds=initial,
            increment_seconds=inc,
            category=classify_tc(initial, inc),
            raw=s,
        )

    # 1e. Multi-session slash: "90+30/30+30" → first session
    m = re.match(r"^(\d+)\+(\d+)/", s)
    if m:
        initial = _parse_minutes_value(int(m.group(1)))
        inc = int(m.group(2))
        return TimeControl(
            initial_seconds=initial,
            increment_seconds=inc,
            category=classify_tc(initial, inc),
            raw=s,
        )

    # 2. No increment: "600", "90"
    m = re.match(r"^(\d+)$", s)
    if m:
        initial = _parse_minutes_value(int(m.group(1)))
        return TimeControl(
            initial_seconds=initial,
            increment_seconds=0,
            category=classify_tc(initial, 0),
            raw=s,
        )

    # 3. HH:MM:SS format: "01:40:30" → 1h40m = 6000s, increment 30s
    m = re.match(r"^(\d+):(\d\d):(\d\d)$", s)
    if m:
        hours = int(m.group(1))
        minutes = int(m.group(2))
        inc = int(m.group(3))
        initial = (hours * 60 + minutes) * 60
        return TimeControl(
            initial_seconds=initial,
            increment_seconds=inc,
            category=classify_tc(initial, inc),
            raw=s,
        )

    # 3b. MM:SS format as time control: "60:30" → 60 min initial + 30s inc
    #     (ambiguous with M:SS clock, but in TimeControl header context, treat as min:inc)
    m = re.match(r"^(\d+):(\d\d)$", s)
    if m:
        initial = int(m.group(1)) * 60
        inc = int(m.group(2))
        return TimeControl(
            initial_seconds=initial,
            increment_seconds=inc,
            category=classify_tc(initial, inc),
            raw=s,
        )

    # 4. Multi-session: "40/6000+30:20/3000+30:900+30"
    #    Extract the first session only.
    m = re.match(r"^\d+/(\d+)\+(\d+)(?::|$)", s)
    if m:
        initial = int(m.group(1))  # already in seconds for this format
        inc = int(m.group(2))
        return TimeControl(
            initial_seconds=initial,
            increment_seconds=inc,
            category=classify_tc(initial, inc),
            raw=s,
        )

    # 5. Descriptive English patterns
    # "90 minutes plus 30 seconds increment"
    m = re.search(r"(\d+)\s*(?:minutes?|min)\s*(?:plus|\+)\s*(\d+)\s*(?:seconds?|sec)", s, re.IGNORECASE)
    if m:
        initial = int(m.group(1)) * 60
        inc = int(m.group(2))
        return TimeControl(
            initial_seconds=initial,
            increment_seconds=inc,
            category=classify_tc(initial, inc),
            raw=s,
        )

    # "90 min + 30 sec"
    m = re.search(r"(\d+)\s*min\s*\+\s*(\d+)\s*sec", s, re.IGNORECASE)
    if m:
        initial = int(m.group(1)) * 60
        inc = int(m.group(2))
        return TimeControl(
            initial_seconds=initial,
            increment_seconds=inc,
            category=classify_tc(initial, inc),
            raw=s,
        )

    # "90 min / 40 + 30 min Rest + 30 sec per move"
    # Try to extract: initial_minutes + increment_seconds
    m = re.search(r"(\d+)\s*min.*?(\d+)\s*sec\s*(?:per\s*move|increment|inc)", s, re.IGNORECASE)
    if m:
        initial = int(m.group(1)) * 60
        inc = int(m.group(2))
        return TimeControl(
            initial_seconds=initial,
            increment_seconds=inc,
            category=classify_tc(initial, inc),
            raw=s,
        )

    # "All moves in 90 minutes plus 30 second increment per move from move 1"
    m = re.search(r"(\d+)\s*minutes?\s*plus\s*(\d+)\s*seconds?", s, re.IGNORECASE)
    if m:
        initial = int(m.group(1)) * 60
        inc = int(m.group(2))
        return TimeControl(
            initial_seconds=initial,
            increment_seconds=inc,
            category=classify_tc(initial, inc),
            raw=s,
        )

    # "90min/40moves+30min+30sec/move starting from move 1"
    m = re.search(r"(\d+)\s*min.*?(\d+)\s*sec/move", s, re.IGNORECASE)
    if m:
        initial = int(m.group(1)) * 60
        inc = int(m.group(2))
        return TimeControl(
            initial_seconds=initial,
            increment_seconds=inc,
            category=classify_tc(initial, inc),
            raw=s,
        )

    # Fallback: try to find any "N min" and "N sec" patterns
    min_match = re.search(r"(\d+)\s*(?:minutes?|min)", s, re.IGNORECASE)
    sec_match = re.search(r"(\d+)\s*(?:seconds?|sec)(?:\s*(?:per|increment|inc|/move))?", s, re.IGNORECASE)
    if min_match:
        initial = int(min_match.group(1)) * 60
        inc = int(sec_match.group(1)) if sec_match else 0
        return TimeControl(
            initial_seconds=initial,
            increment_seconds=inc,
            category=classify_tc(initial, inc),
            raw=s,
        )

    # Could not parse
    return None
