"""Pipeline: JSONL → Parquet extraction with file selection and caching.

Streams JSONL files line-by-line, parses each game's PGN, extracts per-move
features, and writes to monthly Parquet files. Supports glob-based file
selection and caching (skip re-extraction if Parquet already exists).
"""

from __future__ import annotations

import fnmatch
import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
from tqdm import tqdm

from src.config import DATA_DIR, PARQUET_DIR
from src.feature_extraction import MoveRecord, extract_features

logger = logging.getLogger(__name__)


def select_files(patterns: List[str], data_dir: Path = DATA_DIR) -> List[Path]:
    """Select JSONL files matching glob patterns.

    Args:
        patterns: list of glob patterns, e.g. ["2026-*", "2025-*"]
                  These are matched against filenames like "lichess_broadcast_2026-01.jsonl"
    Returns:
        Sorted list of matching file paths.
    """
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    all_files = sorted(data_dir.glob("lichess_broadcast_*.jsonl"))
    if not patterns or patterns == ["*"]:
        return all_files

    selected = []
    for f in all_files:
        fname = f.name
        # Strip the prefix "lichess_broadcast_" and suffix ".jsonl" for pattern matching
        stem = fname.replace("lichess_broadcast_", "").replace(".jsonl", "")
        for pat in patterns:
            # Match against the stem (e.g., "2026-01") or the full filename
            if fnmatch.fnmatch(stem, pat) or fnmatch.fnmatch(fname, pat):
                selected.append(f)
                break

    return sorted(selected)


def _parquet_path_for(jsonl_path: Path) -> Path:
    """Derive the Parquet output path for a given JSONL input file."""
    stem = jsonl_path.stem.replace("lichess_broadcast_", "moves_")
    return PARQUET_DIR / f"{stem}.parquet"


def extract_file(
    jsonl_path: Path,
    force: bool = False,
) -> Optional[Path]:
    """Extract per-move features from a single JSONL file and write to Parquet.

    Args:
        jsonl_path: path to the JSONL input file
        force: if True, re-extract even if Parquet already exists

    Returns:
        Path to the written Parquet file, or None if skipped.
    """
    parquet_path = _parquet_path_for(jsonl_path)

    if parquet_path.exists() and not force:
        logger.info(f"Skipping {jsonl_path.name} (cached: {parquet_path.name})")
        return parquet_path

    records: List[dict] = []
    total_stats: Dict[str, int] = {}
    games_processed = 0
    games_skipped = 0

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in tqdm(f, desc=jsonl_path.name, unit="games"):
            line = line.strip()
            if not line:
                continue

            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                games_skipped += 1
                continue

            pgn = obj.get("pgn", "")
            if not pgn:
                games_skipped += 1
                continue

            move_records, stats = extract_features(pgn)

            # Accumulate stats
            for k, v in stats.items():
                total_stats[k] = total_stats.get(k, 0) + v

            records.extend(asdict(r) for r in move_records)
            games_processed += 1

    if not records:
        logger.warning(f"No move records extracted from {jsonl_path.name}")
        return None

    # Write to Parquet
    df = pd.DataFrame(records)
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(parquet_path, index=False, engine="pyarrow")

    logger.info(
        f"Extracted {len(records)} moves from {games_processed} games "
        f"({games_skipped} skipped) → {parquet_path.name}"
    )
    logger.info(f"  Stats: {total_stats}")

    return parquet_path


def run_extraction(
    patterns: List[str],
    force: bool = False,
) -> List[Path]:
    """Run the full extraction pipeline for selected files.

    Args:
        patterns: glob patterns for file selection
        force: re-extract even if Parquet exists

    Returns:
        List of Parquet file paths produced.
    """
    files = select_files(patterns)
    if not files:
        logger.warning(f"No files matched patterns: {patterns}")
        return []

    logger.info(f"Selected {len(files)} files matching {patterns}")

    parquet_paths = []
    for f in files:
        result = extract_file(f, force=force)
        if result:
            parquet_paths.append(result)

    return parquet_paths


def load_parquet(parquet_paths: Optional[List[Path]] = None) -> pd.DataFrame:
    """Load one or more Parquet files into a single DataFrame.

    Args:
        parquet_paths: explicit list of paths; if None, loads all in PARQUET_DIR

    Returns:
        Concatenated DataFrame of all move records.
    """
    if parquet_paths is None:
        parquet_paths = sorted(PARQUET_DIR.glob("moves_*.parquet"))

    if not parquet_paths:
        raise FileNotFoundError("No Parquet files found. Run extraction first.")

    dfs = []
    for p in parquet_paths:
        dfs.append(pd.read_parquet(p))

    df = pd.concat(dfs, ignore_index=True)
    logger.info(f"Loaded {len(df):,} move records from {len(parquet_paths)} files")
    return df
