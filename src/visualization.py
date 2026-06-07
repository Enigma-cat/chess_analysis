"""Poster-ready visualization generation.

All plots use large fonts, high contrast, and are saved at 300 dpi in both
PNG and PDF formats.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import FIGURES_DIR, FIGURE_DPI, FIGURE_FORMATS, FONT_SCALE, SEABORN_STYLE

logger = logging.getLogger(__name__)

# Apply global style
sns.set_theme(style=SEABORN_STYLE, font_scale=FONT_SCALE)


def _save_fig(fig: plt.Figure, name: str, figures_dir: Path = FIGURES_DIR) -> None:
    """Save figure in all configured formats."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    for fmt in FIGURE_FORMATS:
        path = figures_dir / f"{name}.{fmt}"
        fig.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")
        logger.info(f"Saved {path}")


def plot_binned_scatter(
    move_df: pd.DataFrame,
    x_col: str = "time_spent",
    y_col: str = "wp_loss",
    n_bins: int = 20,
    tc_category: Optional[str] = None,
    figures_dir: Path = FIGURES_DIR,
) -> plt.Figure:
    """Binned scatter plot: log(time_spent) vs mean wp_loss with error bars.

    This is the hero plot for the poster.
    """
    df = move_df.copy()
    if tc_category:
        df = df[df["tc_category"] == tc_category]

    # Log-transform time
    df["log_time"] = np.log10(df[x_col].clip(lower=0.1))

    # Bin by log_time
    df["time_bin"] = pd.qcut(df["log_time"], q=n_bins, labels=False, duplicates="drop")

    binned = df.groupby("time_bin").agg(
        log_time_mean=("log_time", "mean"),
        wp_loss_mean=("y_col", lambda x: df.loc[x.index, y_col].mean()),
        wp_loss_sem=(y_col, "sem"),
        count=(y_col, "count"),
    ).dropna()

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.errorbar(
        binned["log_time_mean"],
        binned["wp_loss_mean"],
        yerr=binned["wp_loss_sem"] * 1.96,  # 95% CI
        fmt="o-",
        capsize=4,
        markersize=6,
        linewidth=2,
        color="#2c7fb8",
    )
    ax.set_xlabel("log₁₀(Time spent per move, seconds)")
    ax.set_ylabel("Mean win-probability loss")
    title = "Thinking Time vs. Move Quality"
    if tc_category:
        title += f" ({tc_category.title()})"
    ax.set_title(title)
    ax.grid(True, alpha=0.3)

    _save_fig(fig, f"binned_scatter{f'_{tc_category}' if tc_category else ''}", figures_dir)
    return fig


def plot_binned_scatter_v2(
    move_df: pd.DataFrame,
    n_bins: int = 20,
    figures_dir: Path = FIGURES_DIR,
) -> plt.Figure:
    """Binned scatter plot — fixed version that works on raw move data."""
    df = move_df.copy()
    df["log_time"] = np.log10(df["time_spent"].clip(lower=0.1))

    df["time_bin"] = pd.qcut(df["log_time"], q=n_bins, labels=False, duplicates="drop")

    binned = df.groupby("time_bin", dropna=True).agg(
        log_time_mean=("log_time", "mean"),
        wp_loss_mean=("wp_loss", "mean"),
        wp_loss_sem=("wp_loss", "sem"),
        count=("wp_loss", "count"),
    ).dropna()

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.errorbar(
        binned["log_time_mean"],
        binned["wp_loss_mean"],
        yerr=binned["wp_loss_sem"] * 1.96,
        fmt="o-",
        capsize=4,
        markersize=6,
        linewidth=2,
        color="#2c7fb8",
    )
    ax.set_xlabel("log10(Time spent per move, seconds)")
    ax.set_ylabel("Mean win-probability loss per move")
    ax.set_title("Thinking Time vs. Move Quality")
    ax.grid(True, alpha=0.3)

    _save_fig(fig, "binned_scatter", figures_dir)
    return fig


def plot_elo_comparison(
    move_df: pd.DataFrame,
    n_bins: int = 15,
    figures_dir: Path = FIGURES_DIR,
) -> plt.Figure:
    """Faceted binned scatter: one panel per Elo band."""
    df = move_df.copy()
    df["log_time"] = np.log10(df["time_spent"].clip(lower=0.1))
    df["time_bin"] = pd.qcut(df["log_time"], q=n_bins, labels=False, duplicates="drop")

    elo_bands = sorted(df["elo_band"].unique())
    n_bands = len(elo_bands)

    fig, axes = plt.subplots(2, (n_bands + 1) // 2, figsize=(5 * n_bands, 10), sharey=True)
    axes = axes.flatten()

    for i, band in enumerate(elo_bands):
        ax = axes[i]
        band_df = df[df["elo_band"] == band]
        if len(band_df) < 100:
            ax.set_title(f"{band}\n(n={len(band_df)}, too few)")
            continue

        binned = band_df.groupby("time_bin", dropna=True).agg(
            log_time_mean=("log_time", "mean"),
            wp_loss_mean=("wp_loss", "mean"),
            wp_loss_sem=("wp_loss", "sem"),
        ).dropna()

        ax.errorbar(
            binned["log_time_mean"],
            binned["wp_loss_mean"],
            yerr=binned["wp_loss_sem"] * 1.96,
            fmt="o-",
            capsize=3,
            markersize=5,
            linewidth=1.5,
        )
        ax.set_title(f"{band}\n(n={len(band_df):,})")
        ax.set_xlabel("log10(time)")
        if i % ((n_bands + 1) // 2) == 0:
            ax.set_ylabel("Mean wp_loss")
        ax.grid(True, alpha=0.3)

    # Hide unused axes
    for j in range(n_bands, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Thinking Time vs. Move Quality by Elo Band", fontsize=16, y=1.02)
    fig.tight_layout()

    _save_fig(fig, "elo_comparison", figures_dir)
    return fig


def plot_heatmap(
    move_df: pd.DataFrame,
    figures_dir: Path = FIGURES_DIR,
) -> plt.Figure:
    """Heatmap: Elo band × time-quintile → mean wp_loss."""
    df = move_df.copy()
    df["log_time"] = np.log10(df["time_spent"].clip(lower=0.1))

    # Create time quintile labels — use pd.cut after qcut to handle duplicate edges
    try:
        df["time_quintile"] = pd.qcut(df["log_time"], q=5, duplicates="drop")
    except ValueError:
        df["time_quintile"] = pd.cut(df["log_time"], bins=5)

    # Rename bin labels to something readable
    quintile_labels = {cat: f"Q{i+1}" for i, cat in enumerate(sorted(df["time_quintile"].unique()))}
    df["time_quintile"] = df["time_quintile"].map(quintile_labels)

    pivot = df.pivot_table(
        values="wp_loss",
        index="elo_band",
        columns="time_quintile",
        aggfunc="mean",
    )

    # Reorder index by Elo
    elo_order = ["<1600", "1600-1999", "2000-2199", "2200-2399", "2400-2599", "2600+"]
    pivot = pivot.reindex([b for b in elo_order if b in pivot.index])

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        pivot,
        annot=True,
        fmt=".3f",
        cmap="YlOrRd",
        ax=ax,
        linewidths=0.5,
    )
    ax.set_title("Mean Win-Probability Loss by Elo Band × Time Quintile")
    ax.set_ylabel("Elo Band")
    ax.set_xlabel("Thinking Time Quintile")

    _save_fig(fig, "heatmap_elo_time", figures_dir)
    return fig


def plot_time_distribution(
    move_df: pd.DataFrame,
    figures_dir: Path = FIGURES_DIR,
) -> plt.Figure:
    """Histogram of time_spent by TC category (log scale)."""
    df = move_df.copy()

    fig, ax = plt.subplots(figsize=(10, 6))
    for tc_cat in ["classical", "rapid", "blitz"]:
        subset = df[df["tc_category"] == tc_cat]["time_spent"]
        if len(subset) == 0:
            continue
        ax.hist(
            subset.clip(upper=subset.quantile(0.99)),
            bins=80,
            alpha=0.5,
            label=f"{tc_cat.title()} (n={len(subset):,})",
            density=True,
        )

    ax.set_xlabel("Time spent per move (seconds)")
    ax.set_ylabel("Density")
    ax.set_title("Distribution of Thinking Time by Time Control Category")
    ax.legend()
    ax.set_xlim(0, None)

    _save_fig(fig, "time_distribution", figures_dir)
    return fig


def plot_phase_comparison(
    move_df: pd.DataFrame,
    n_bins: int = 15,
    figures_dir: Path = FIGURES_DIR,
) -> plt.Figure:
    """Side-by-side: middlegame vs endgame binned scatter."""
    df = move_df.copy()
    df["log_time"] = np.log10(df["time_spent"].clip(lower=0.1))

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)

    for ax, phase in zip(axes, ["middlegame", "endgame"]):
        phase_df = df[df["game_phase"] == phase]
        if len(phase_df) < 100:
            ax.set_title(f"{phase.title()}\n(too few moves)")
            continue

        phase_df = phase_df.copy()
        phase_df["time_bin"] = pd.qcut(
            phase_df["log_time"], q=n_bins, labels=False, duplicates="drop"
        )
        binned = phase_df.groupby("time_bin", dropna=True).agg(
            log_time_mean=("log_time", "mean"),
            wp_loss_mean=("wp_loss", "mean"),
            wp_loss_sem=("wp_loss", "sem"),
        ).dropna()

        ax.errorbar(
            binned["log_time_mean"],
            binned["wp_loss_mean"],
            yerr=binned["wp_loss_sem"] * 1.96,
            fmt="o-",
            capsize=3,
            markersize=5,
            linewidth=1.5,
        )
        ax.set_title(f"{phase.title()} (n={len(phase_df):,})")
        ax.set_xlabel("log10(time)")
        ax.set_ylabel("Mean wp_loss")
        ax.grid(True, alpha=0.3)

    fig.suptitle("Thinking Time vs. Move Quality by Game Phase", fontsize=16)
    fig.tight_layout()

    _save_fig(fig, "phase_comparison", figures_dir)
    return fig


def generate_all_plots(
    move_df: pd.DataFrame,
    figures_dir: Path = FIGURES_DIR,
) -> List[plt.Figure]:
    """Generate all visualization plots."""
    figures = []

    logger.info("Generating binned scatter plot...")
    figures.append(plot_binned_scatter_v2(move_df, figures_dir=figures_dir))

    logger.info("Generating Elo band comparison...")
    figures.append(plot_elo_comparison(move_df, figures_dir=figures_dir))

    logger.info("Generating heatmap...")
    figures.append(plot_heatmap(move_df, figures_dir=figures_dir))

    logger.info("Generating time distribution...")
    figures.append(plot_time_distribution(move_df, figures_dir=figures_dir))

    logger.info("Generating phase comparison...")
    figures.append(plot_phase_comparison(move_df, figures_dir=figures_dir))

    return figures
