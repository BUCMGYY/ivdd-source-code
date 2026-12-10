#!/usr/bin/env python3
"""Build Supplementary Figure S1 from the frozen canonical WGCNA table.

This script performs presentation-only assembly. It does not rerun WGCNA,
recalculate correlations, recompute Fisher tests, or imply independent
validation or causality.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, ListedColormap


ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
SOURCE = FIG / "source_data" / "SupplementaryFigureS1_WGCNA_module_context.csv"
OUT = FIG / "Supplementary_Figure_S1_WGCNA_module_context"
EXPECTED_SHA256 = "8e9686641a4083003fc784068c7452224e479e9293dde27d9ebd7de58ef2cf28"

MODULE_COLORS = {
    "green": "#4C956C",
    "yellow": "#D7B24D",
    "turquoise": "#4D9FA3",
    "brown": "#9A6B4F",
    "blue": "#5B87B2",
}
INK = "#1C1C1C"
NEUTRAL = "#8B8F94"
GRID = "#E8EAEC"
ROW_ORDER = ["blue", "brown", "turquoise", "yellow", "green"]
CORR_LIMIT = 0.40


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def configure() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7,
            "axes.titlesize": 7.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 7,
            "xtick.labelsize": 6.2,
            "ytick.labelsize": 6.2,
            "axes.linewidth": 0.75,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )


def verify(data: pd.DataFrame) -> None:
    expected = [
        "module",
        "size",
        "degen_cor",
        "degen_p",
        "mech_genes",
        "mech_fisher_p",
    ]
    if sha256(SOURCE) != EXPECTED_SHA256:
        raise RuntimeError("Supplementary Figure S1 source hash changed")
    if list(data.columns) != expected:
        raise RuntimeError(f"Unexpected S1 columns: {list(data.columns)}")
    if set(data["module"]) != set(MODULE_COLORS) or len(data) != 5:
        raise RuntimeError("Expected exactly the five canonical WGCNA modules")
    if data.isna().any().any() or not np.isfinite(data.select_dtypes("number")).all().all():
        raise RuntimeError("Missing or non-finite S1 values")
    if data["module"].duplicated().any():
        raise RuntimeError("Duplicated WGCNA module")
    if not data["degen_cor"].between(-1, 1).all():
        raise RuntimeError("Correlation outside [-1, 1]")
    if not data["degen_p"].between(0, 1).all() or not data["mech_fisher_p"].between(0, 1).all():
        raise RuntimeError("P value outside [0, 1]")
    if (data["size"] <= 0).any() or (data["mech_genes"] < 0).any() or (data["mech_genes"] > data["size"]).any():
        raise RuntimeError("Invalid module size or overlap count")


def panel_label(ax: plt.Axes, label: str, x: float = -0.10, y: float = 1.09) -> None:
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        fontsize=9.1,
        fontweight="bold",
        va="top",
        ha="left",
        color=INK,
    )


def p_text(value: float) -> str:
    if value < 0.001:
        return f"{value:.2e}"
    return f"{value:.3f}"


def signed_r_text(value: float) -> str:
    sign = "+" if value >= 0 else "−"
    return f"{sign}{abs(value):.3f}"


def fisher_text(value: float) -> str:
    if np.isclose(value, 0.000344):
        return r"Fisher P = 3.44 × 10$^{-4}$"
    return f"Fisher P = {value:.3f}"


def style_axis(ax: plt.Axes) -> None:
    ax.tick_params(length=3, width=0.65, color="#333333")
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, linewidth=0.65)


def main() -> None:
    configure()
    data = pd.read_csv(SOURCE)
    verify(data)
    data = (
        data.set_index("module")
        .loc[ROW_ORDER]
        .reset_index()
    )
    y = np.arange(len(data), dtype=float)
    labels = [f"{row.module} ({int(row.size)})" for row in data.itertuples()]

    # Fixed full-width BMC canvas: 170 × 90 mm. Quantitative values are read
    # directly from the frozen source table and are not recomputed here.
    fig = plt.figure(figsize=(6.6929, 3.5433), facecolor="white")
    outer = fig.add_gridspec(
        1,
        2,
        width_ratios=[0.82, 1.18],
        wspace=0.34,
        left=0.145,
        right=0.985,
        top=0.755,
        bottom=0.20,
    )
    left = outer[0].subgridspec(1, 3, width_ratios=[0.08, 0.78, 0.08], wspace=0.18)
    ax_strip = fig.add_subplot(left[0])
    ax_heat = fig.add_subplot(left[1], sharey=ax_strip)
    cax = fig.add_subplot(left[2])

    # Panel A: standard WGCNA-style one-trait module–trait heatmap.
    strip_cmap = ListedColormap([MODULE_COLORS[module] for module in ROW_ORDER])
    ax_strip.imshow(
        np.arange(len(data), dtype=float).reshape(-1, 1),
        cmap=strip_cmap,
        interpolation="nearest",
        aspect="auto",
        origin="upper",
    )
    ax_strip.set_xticks([])
    ax_strip.set_yticks(y, labels)
    ax_strip.tick_params(axis="y", length=0, pad=4)
    for tick, module in zip(ax_strip.get_yticklabels(), data["module"]):
        tick.set_color(MODULE_COLORS[module])
        tick.set_fontweight("bold")
    for spine in ax_strip.spines.values():
        spine.set_visible(False)

    corr_cmap = LinearSegmentedColormap.from_list(
        "muted_correlation",
        ["#4D76A5", "#F7F7F5", "#B65E60"],
    )
    corr = data["degen_cor"].to_numpy(dtype=float).reshape(-1, 1)
    image = ax_heat.imshow(
        corr,
        cmap=corr_cmap,
        vmin=-CORR_LIMIT,
        vmax=CORR_LIMIT,
        interpolation="nearest",
        aspect="auto",
        origin="upper",
    )
    ax_heat.set_xticks([0], ["Degeneration"])
    ax_heat.xaxis.tick_top()
    ax_heat.tick_params(axis="x", length=0, pad=5)
    ax_heat.tick_params(axis="y", left=False, labelleft=False)
    ax_heat.set_xticks(np.arange(-0.5, 1, 1), minor=True)
    ax_heat.set_yticks(np.arange(-0.5, len(data), 1), minor=True)
    ax_heat.grid(which="minor", color="white", linewidth=1.2)
    ax_heat.tick_params(which="minor", bottom=False, left=False)
    for spine in ax_heat.spines.values():
        spine.set_visible(False)
    for i, row in enumerate(data.itertuples()):
        text_color = "white" if abs(row.degen_cor) >= 0.29 else INK
        ax_heat.text(
            0,
            i,
            f"r = {signed_r_text(row.degen_cor)}\n(P = {p_text(row.degen_p)})",
            ha="center",
            va="center",
            fontsize=5.9,
            color=text_color,
            linespacing=1.22,
            fontweight="bold" if row.degen_p < 0.05 else "normal",
        )
    colorbar = fig.colorbar(image, cax=cax, orientation="vertical")
    colorbar.set_ticks([-CORR_LIMIT, 0, CORR_LIMIT])
    colorbar.set_ticklabels(["−0.4", "0", "+0.4"])
    colorbar.ax.tick_params(length=2, width=0.6, labelsize=5.7, pad=2)
    colorbar.outline.set_linewidth(0.55)
    colorbar.set_label("Pearson r", fontsize=6.2, labelpad=3)

    # Panel B: row-aligned mechanics-gene counts with exact Fisher P values.
    ax = fig.add_subplot(outer[1])
    for i, row in enumerate(data.itertuples()):
        color = MODULE_COLORS[row.module]
        width = float(row.mech_genes)
        ax.barh(
            i,
            width,
            height=0.62,
            color=color,
            edgecolor="#5C4336" if row.module == "brown" else INK,
            linewidth=0.85 if row.module == "brown" else 0.55,
            alpha=0.96 if row.module == "brown" else 0.78,
            zorder=2,
        )
        ax.scatter(
            width,
            i,
            s=24 if row.mech_genes else 18,
            marker="o",
            facecolor="white",
            edgecolor=color,
            linewidth=1.0,
            zorder=3,
        )
        ax.text(
            5.32,
            i,
            fisher_text(row.mech_fisher_p),
            va="center",
            ha="left",
            fontsize=5.8,
            color="#6E4938" if row.module == "brown" else "#555A60",
            fontweight="bold" if row.mech_fisher_p < 0.05 else "normal",
        )
    ax.set_yticks(y, [""] * len(data))
    ax.set_xlim(0, 8.35)
    ax.set_ylim(len(data) - 0.5, -0.5)
    ax.set_xticks(np.arange(0, 6, 1))
    ax.set_xlabel("Mechanics-associated genes in module (count)")
    style_axis(ax)

    panel_a_left = ax_strip.get_position().x0
    panel_a_right = cax.get_position().x1
    fig.text(
        panel_a_left - 0.025,
        0.925,
        "A",
        fontsize=9.1,
        fontweight="bold",
        ha="left",
        va="top",
        color=INK,
    )
    fig.text(
        panel_a_left,
        0.925,
        "Module eigengene associations\nwith degeneration",
        fontsize=7.3,
        fontweight="bold",
        ha="left",
        va="top",
        color=INK,
        linespacing=1.08,
    )
    panel_b_left = ax.get_position().x0
    panel_b_right = ax.get_position().x1
    fig.text(
        panel_b_left - 0.035,
        0.925,
        "B",
        fontsize=9.1,
        fontweight="bold",
        ha="left",
        va="top",
        color=INK,
    )
    fig.text(
        panel_b_left + 0.010,
        0.925,
        "Enrichment of mechanics-associated genes\nby module",
        fontsize=7.3,
        fontweight="bold",
        ha="left",
        va="top",
        color=INK,
        linespacing=1.08,
    )
    fig.savefig(OUT.with_suffix(".svg"))
    fig.savefig(OUT.with_suffix(".pdf"))
    fig.savefig(OUT.with_suffix(".png"), dpi=300)
    fig.savefig(
        OUT.with_suffix(".tiff"),
        dpi=600,
        pil_kwargs={"compression": "tiff_lzw"},
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
