"""Shared publication style for interval and forest plots.

The visual structure inherits only typography, row-banding, capped intervals,
pooled-estimate emphasis and restrained group colours from the reviewed Prism
templates. Statistical scales and estimators remain source-data specific.
"""
from __future__ import annotations

import matplotlib.pyplot as plt


FOREST_BAND = "#F4F6F8"
FOREST_GRID = "#DDE2E6"
FOREST_REFERENCE = "#656B70"
FOREST_INK = "#25282B"


def shade_rows(ax, y_values, *, start_with_band: bool = True, alpha: float = 1.0) -> None:
    """Add alternating horizontal bands centred on the supplied row positions."""
    ordered = list(y_values)
    for idx, y in enumerate(ordered):
        if (idx % 2 == 0) == start_with_band:
            ax.axhspan(y - 0.42, y + 0.42, color=FOREST_BAND, alpha=alpha,
                       linewidth=0, zorder=0)


def draw_ci(ax, y, estimate, low, high, color, *, pooled: bool = False,
            marker: str | None = None, open_marker: bool = False,
            cap_height: float = 0.075, zorder: int = 3) -> None:
    """Draw a capped confidence interval with a consistently sized point estimate."""
    line_width = 1.45 if pooled else 1.0
    point_size = 36 if pooled else 21
    marker = marker or ("D" if pooled else "o")
    ax.hlines(y, low, high, color=color, linewidth=line_width, zorder=zorder - 1)
    ax.vlines([low, high], y - cap_height, y + cap_height, color=color,
              linewidth=line_width * 0.85, zorder=zorder - 1)
    ax.scatter(estimate, y, s=point_size, marker=marker,
               facecolor="white" if open_marker else color, edgecolor=color,
               linewidth=1.0 if open_marker else 0.55, zorder=zorder)


def style_forest_axis(ax, *, reference: float = 0.0, grid: bool = True) -> None:
    """Apply the shared reference line, grid, spines and tick styling."""
    ax.axvline(reference, color=FOREST_REFERENCE, linestyle=(0, (4, 3)),
               linewidth=0.8, zorder=1)
    ax.set_axisbelow(True)
    if grid:
        ax.grid(axis="x", color=FOREST_GRID, linewidth=0.45, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(FOREST_INK)
    ax.spines["bottom"].set_color(FOREST_INK)
    ax.spines["left"].set_linewidth(0.75)
    ax.spines["bottom"].set_linewidth(0.75)
    ax.tick_params(axis="both", width=0.7, length=3, colors=FOREST_INK)


def add_value_header(ax, text: str, *, x: float = 1.02, y: float = 1.015,
                     ha: str = "left", va: str = "bottom",
                     fontsize: float = 5.2) -> None:
    """Add a compact header over a numeric value column."""
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va,
            fontsize=fontsize, fontweight="bold", color=FOREST_INK,
            linespacing=1.05, clip_on=False)


def color_ticklabels(ax, colors, *, bold_indices=()) -> None:
    """Apply group colours to y tick labels without changing their text."""
    bold = set(bold_indices)
    for idx, (label, color) in enumerate(zip(ax.get_yticklabels(), colors)):
        label.set_color(color)
        if idx in bold:
            label.set_fontweight("bold")
