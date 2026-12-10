#!/usr/bin/env python3
"""Build Supplementary Figure S6 from frozen PIEZO1 membrane source data.

This script performs presentation-only assembly. It does not rerun molecular
dynamics, recalculate trajectories, or infer channel gating.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
SOURCE = FIG / "source_data"
OUT = FIG / "Supplementary_Figure_S6_PIEZO1_membrane_biophysics"

FOOTPRINT = SOURCE / "SupplementaryFigureS6_CG_footprint_seeds.csv"
ALL_ATOM = SOURCE / "SupplementaryFigureS6_all_atom_stability.csv"
MEMBRANE_PANEL = SOURCE / "SupplementaryFigureS6_panel_a_membrane_footprint.png"

COLORS = {
    "ink": "#1C1C1C",
    "neutral": "#858B93",
    "blue": "#2F6F9F",
    "green": "#2E8B57",
    "coral": "#D95F4B",
    "violet": "#7564A8",
    "pale_coral": "#FAD8CC",
}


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
            "legend.fontsize": 5.8,
            "axes.linewidth": 0.75,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )


def panel_label(ax: plt.Axes, label: str, x: float = -0.10, y: float = 1.08) -> None:
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        fontsize=9.1,
        fontweight="bold",
        va="top",
        ha="left",
        color=COLORS["ink"],
    )


def style_axis(ax: plt.Axes) -> None:
    ax.tick_params(length=3, width=0.65, color="#333333")
    ax.grid(False)


def verify_inputs(footprint: pd.DataFrame, all_atom: pd.DataFrame) -> None:
    expected_footprint = {
        "seed",
        "frames_analysed",
        "footprint_depth_nm",
        "within_seed_sd_nm",
    }
    expected_all_atom = {
        "time_ns",
        "ca_rmsd_A",
        "rg_A",
        "memb_ca_frac",
        "pp_thickness_A",
    }
    if set(footprint.columns) != expected_footprint:
        raise RuntimeError("Unexpected Supplementary Figure S6 footprint columns")
    if not expected_all_atom.issubset(all_atom.columns):
        raise RuntimeError("Unexpected Supplementary Figure S6 all-atom columns")
    if footprint["seed"].tolist() != ["rep1", "rep2", "rep3"]:
        raise RuntimeError("Expected exactly the three audited footprint seeds")
    if footprint.isna().any().any() or all_atom[list(expected_all_atom)].isna().any().any():
        raise RuntimeError("Missing values detected in Supplementary Figure S6 source data")
    if not MEMBRANE_PANEL.is_file():
        raise FileNotFoundError(MEMBRANE_PANEL)


def main() -> None:
    configure()
    footprint = pd.read_csv(FOOTPRINT)
    all_atom = pd.read_csv(ALL_ATOM)
    verify_inputs(footprint, all_atom)

    # Fixed BMC full-page canvas: 170 x 165 mm. No conclusion-style suptitle.
    fig = plt.figure(figsize=(6.6929, 6.4961), facecolor="white")
    grid = GridSpec(
        2,
        3,
        figure=fig,
        height_ratios=[1.08, 0.92],
        width_ratios=[1.24, 1.0, 0.82],
        hspace=0.42,
        wspace=0.38,
    )

    ax_a = fig.add_subplot(grid[0, :2])
    membrane = Image.open(MEMBRANE_PANEL).convert("RGB").crop((0, 70, 1600, 1010))
    ax_a.imshow(np.asarray(membrane))
    ax_a.set_xticks([])
    ax_a.set_yticks([])
    ax_a.set_title("Coarse-grained membrane footprint", loc="left")
    panel_label(ax_a, "A", x=-0.02, y=1.03)
    for spine in ax_a.spines.values():
        spine.set_visible(False)

    ax_b = fig.add_subplot(grid[0, 2])
    y = np.arange(len(footprint))[::-1] + 1
    for pos, row in zip(y, footprint.itertuples()):
        ax_b.errorbar(
            row.footprint_depth_nm,
            pos,
            xerr=row.within_seed_sd_nm,
            fmt="o",
            ms=5.3,
            mfc=COLORS["pale_coral"],
            mec=COLORS["coral"],
            ecolor=COLORS["coral"],
            capsize=2,
            lw=1.0,
        )
    mean = float(footprint["footprint_depth_nm"].mean())
    sd = float(footprint["footprint_depth_nm"].std(ddof=1))
    ax_b.errorbar(
        mean,
        0,
        xerr=sd,
        fmt="D",
        ms=5.3,
        color=COLORS["coral"],
        capsize=2,
        lw=1.2,
    )
    ax_b.axvline(0, color=COLORS["neutral"], ls=(0, (3, 2)), lw=0.8)
    ax_b.set_yticks([0, *y], ["Mean ± SD", *footprint["seed"].tolist()])
    ax_b.set_xlim(-3.8, 0.25)
    ax_b.set_xlabel("Footprint depth (nm)")
    ax_b.set_title("Footprint depth across seeds", loc="left")
    ax_b.text(
        0.96,
        0.80,
        f"{mean:.1f} ± {sd:.1f} nm",
        transform=ax_b.transAxes,
        ha="right",
        va="center",
        fontsize=5.7,
        color=COLORS["coral"],
        fontweight="bold",
    )
    panel_label(ax_b, "B")
    style_axis(ax_b)

    ax_c = fig.add_subplot(grid[1, 0])
    ax_c.plot(all_atom["time_ns"], all_atom["ca_rmsd_A"], color=COLORS["blue"], lw=1.1)
    ax_c.set_xlabel("Simulation time (ns)")
    ax_c.set_ylabel("Cα RMSD (Å)")
    ax_c.set_title("All-atom Cα RMSD", loc="left")
    panel_label(ax_c, "C")
    style_axis(ax_c)

    ax_d = fig.add_subplot(grid[1, 1])
    ax_d.plot(all_atom["time_ns"], all_atom["rg_A"], color=COLORS["green"], lw=1.1)
    ax_d.set_xlabel("Simulation time (ns)")
    ax_d.set_ylabel("Backbone R$_g$ (Å)")
    ax_d.set_title("Backbone radius of gyration", loc="left")
    panel_label(ax_d, "D")
    style_axis(ax_d)

    ax_e = fig.add_subplot(grid[1, 2])
    ax_e.plot(
        all_atom["time_ns"],
        all_atom["memb_ca_frac"],
        color=COLORS["coral"],
        lw=1.1,
    )
    ax_e.set_xlabel("Simulation time (ns)")
    ax_e.set_ylabel("Membrane-embedded Cα fraction", color=COLORS["coral"])
    ax_e.tick_params(axis="y", labelcolor=COLORS["coral"])
    twin = ax_e.twinx()
    twin.plot(
        all_atom["time_ns"],
        all_atom["pp_thickness_A"],
        color=COLORS["violet"],
        lw=1.0,
    )
    twin.set_ylabel("P–P separation (Å)", color=COLORS["violet"])
    twin.tick_params(axis="y", labelcolor=COLORS["violet"], length=3, width=0.65)
    twin.spines["top"].set_visible(False)
    twin.spines["right"].set_visible(True)
    ax_e.set_title("Membrane-relaxation diagnostics", loc="left")
    panel_label(ax_e, "E")
    style_axis(ax_e)

    fig.subplots_adjust(left=0.075, right=0.935, top=0.965, bottom=0.095)
    fig.savefig(OUT.with_suffix(".svg"))
    fig.savefig(OUT.with_suffix(".pdf"))
    fig.savefig(
        OUT.with_suffix(".tiff"),
        dpi=600,
        pil_kwargs={"compression": "tiff_lzw"},
    )
    fig.savefig(OUT.with_suffix(".png"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
