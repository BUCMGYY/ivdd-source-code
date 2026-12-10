#!/usr/bin/env python3
"""Create Supplementary Figure S5 from the audited soluble-complex data."""
from __future__ import annotations

from pathlib import Path
import shutil

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


ROOT = Path(r".\SERVER_TASK_4_LOCAL_REVISION_20260825")
PACKAGE = ROOT / "server_returns" / "STRUCTURAL2_DERIVED_DELTA_20260826"
DATA = PACKAGE / "source_data"
AUDIT = ROOT / "qa" / "structural2_local_audit"
FIG = ROOT / "figures"
SOURCE = FIG / "source_data"
OUT = FIG / "Supplementary_Figure_S5_soluble_complex_dynamics"

COMPLEXES = [
    "ROCK1_Y27632",
    "TGFBR1_SB505124",
    "TRPV4_GSK1016790A",
    "TRPV4_HC067047",
]
LABELS = {
    "ROCK1_Y27632": "ROCK1–Y-27632",
    "TGFBR1_SB505124": "TGFBR1–SB505124",
    "TRPV4_GSK1016790A": "TRPV4–GSK1016790A",
    "TRPV4_HC067047": "TRPV4–HC-067047",
}
SHORT_LABELS = {
    "ROCK1_Y27632": "ROCK1",
    "TGFBR1_SB505124": "TGFBR1",
    "TRPV4_GSK1016790A": "TRPV4–GSK",
    "TRPV4_HC067047": "TRPV4–HC",
}
COLORS = {
    "ROCK1_Y27632": "#5F6874",
    "TGFBR1_SB505124": "#765B9B",
    "TRPV4_GSK1016790A": "#168798",
    "TRPV4_HC067047": "#D28732",
}
BLOCK_MID_20 = {"0_20": 10, "20_40": 30, "40_60": 50, "60_80": 70, "80_100": 90}
BLOCK_MID_10 = {"50_60": 55, "60_70": 65, "70_80": 75, "80_90": 85, "90_100": 95}
SEED_OFFSETS = {"rep1": -0.08, "rep2": 0.0, "rep3": 0.08}


def configure() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "font.size": 7,
        "axes.titlesize": 7.5,
        "axes.labelsize": 7,
        "xtick.labelsize": 6.2,
        "ytick.labelsize": 6.2,
        "legend.fontsize": 5.8,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.75,
        "legend.frameon": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    })


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA / name, sep="\t")


def panel_label(ax, label: str, x=-0.11, y=1.08) -> None:
    ax.text(x, y, label, transform=ax.transAxes, fontsize=9.1, fontweight="bold",
            va="top", ha="left", color="#171717")


def style_axis(ax) -> None:
    ax.tick_params(length=3, width=0.65, color="#333333")
    ax.grid(False)


def mean_sd(data: pd.DataFrame, value: str, groups: list[str]) -> pd.DataFrame:
    return data.groupby(groups)[value].agg(["mean", "std", "count"]).reset_index()


def draw_seed_time_series(ax, data: pd.DataFrame, value: str, x_col: str,
                          y_label: str, zero_line=False, legend=False, band=True) -> None:
    for complex_name in COMPLEXES:
        color = COLORS[complex_name]
        subset = data[data["complex"] == complex_name].copy()
        summary = mean_sd(subset, value, [x_col]).sort_values(x_col)
        x = summary[x_col].to_numpy(float)
        y = summary["mean"].to_numpy(float)
        sd = summary["std"].fillna(0).to_numpy(float)
        if band:
            ax.fill_between(x, y - sd, y + sd, color=color, alpha=0.09, linewidth=0)
        else:
            ax.errorbar(x, y, yerr=sd, fmt="none", ecolor=color, alpha=0.62,
                        elinewidth=0.9, capsize=2.0, zorder=2)
        ax.plot(x, y, color=color, lw=1.65, marker="o", ms=3.2,
                markeredgecolor="white", markeredgewidth=0.45, zorder=3)
        for replicate, rep_data in subset.groupby("replicate"):
            rep_data = rep_data.sort_values(x_col)
            ax.scatter(rep_data[x_col], rep_data[value], s=7, color=color,
                       alpha=0.45, edgecolor="none", zorder=2)
    if zero_line:
        ax.axhline(0, color="#999999", lw=0.7, ls=(0, (2, 2)), zorder=0)
    ax.set_ylabel(y_label)
    style_axis(ax)
    if legend:
        handles = [Line2D([0], [0], color=COLORS[c], marker="o", lw=1.5, ms=3.5,
                          label=SHORT_LABELS[c]) for c in COMPLEXES]
        ax.legend(handles=handles, loc="best", ncol=2, columnspacing=0.8, handletextpad=0.45)


def draw_panel_a(ax, late: pd.DataFrame) -> None:
    panel_label(ax, "A", x=-0.07, y=1.04)
    xbase = np.arange(len(COMPLEXES), dtype=float)
    metrics = [
        ("complex_heavy_rmsd_nm", "Complex RMSD", -0.14, "s", "#56616E"),
        ("ligand_heavy_rmsd_nm", "Ligand RMSD", 0.14, "o", "#D86767"),
    ]
    for metric, label, shift, marker, color in metrics:
        for x, complex_name in zip(xbase, COMPLEXES):
            subset = late[late["complex"] == complex_name]
            values = subset[metric].to_numpy(float)
            mean = values.mean()
            sd = values.std(ddof=1)
            for (_, row), jitter in zip(subset.sort_values("replicate").iterrows(), [-0.045, 0, 0.045]):
                ax.scatter(x + shift + jitter, row[metric], s=16, marker=marker,
                           facecolor="white", edgecolor=color, linewidth=0.8, zorder=3)
            ax.errorbar(x + shift, mean, yerr=sd, fmt=marker, color=color,
                        markerfacecolor=color, markeredgecolor="white", markeredgewidth=0.55,
                        markersize=5.3, capsize=2.3, elinewidth=1.1, zorder=4)
    ax.set_xticks(xbase, [LABELS[c].replace("–", "–\n", 1) for c in COMPLEXES])
    ax.set_ylabel("Heavy-atom RMSD (nm)")
    ax.set_ylim(0, max(late["ligand_heavy_rmsd_nm"].max(), late["complex_heavy_rmsd_nm"].max()) * 1.13)
    handles = [
        Line2D([0], [0], marker="s", color="#56616E", markerfacecolor="#56616E",
               lw=0, ms=5, label="complex heavy-atom RMSD"),
        Line2D([0], [0], marker="o", color="#D86767", markerfacecolor="#D86767",
               lw=0, ms=5, label="ligand heavy-atom RMSD"),
        Line2D([0], [0], marker="o", color="#555555", markerfacecolor="white",
               lw=0, ms=4, label="individual trajectories; filled = mean ± SD"),
    ]
    ax.legend(handles=handles, loc="upper left", ncol=3, columnspacing=0.9, handletextpad=0.4)
    style_axis(ax)


def draw_decomposition(ax, energy: pd.DataFrame, terms: list[str], panel: str,
                       ylabel: str) -> None:
    panel_label(ax, panel, x=-0.055, y=1.06)
    xbase = np.arange(len(COMPLEXES), dtype=float)
    term_style = {
        "EEL": ("#3E6FB0", "o"),
        "EGB": ("#C75B62", "s"),
        "VDWAALS": ("#268A8A", "o"),
        "ESURF": ("#D39A32", "s"),
    }
    offsets = np.linspace(-0.13, 0.13, len(terms))
    for term, offset in zip(terms, offsets):
        color, marker = term_style[term]
        for x, complex_name in zip(xbase, COMPLEXES):
            subset = energy[(energy["complex"] == complex_name) & (energy["term"] == term)].sort_values("replicate")
            values = subset["mean_kcal_mol"].to_numpy(float)
            for (_, row), jitter in zip(subset.iterrows(), [-0.035, 0, 0.035]):
                ax.scatter(x + offset + jitter, row["mean_kcal_mol"], s=13, marker=marker,
                           facecolor="white", edgecolor=color, linewidth=0.75, zorder=3)
            ax.errorbar(x + offset, values.mean(), yerr=values.std(ddof=1), fmt=marker,
                        color=color, markerfacecolor=color, markeredgecolor="white",
                        markeredgewidth=0.45, markersize=4.8, capsize=2.1, elinewidth=1.0, zorder=4)
    ax.axhline(0, color="#999999", lw=0.7, ls=(0, (2, 2)), zorder=0)
    ax.set_xticks(xbase, [SHORT_LABELS[c].replace("–", "–\n") for c in COMPLEXES])
    ax.set_ylabel(ylabel)
    handles = [Line2D([0], [0], marker=term_style[t][1], color=term_style[t][0],
                      markerfacecolor=term_style[t][0], lw=0, ms=4.5, label=t) for t in terms]
    ax.legend(handles=handles, loc="best", ncol=len(terms), columnspacing=0.8, handletextpad=0.35)
    style_axis(ax)


def main() -> None:
    configure()
    FIG.mkdir(parents=True, exist_ok=True)
    SOURCE.mkdir(parents=True, exist_ok=True)

    audit_checks = pd.read_csv(AUDIT / "structural2_local_audit_checks.csv")
    if not (audit_checks["status"] == "PASS").all():
        raise RuntimeError("Structural 2 audit has not passed")

    metric_blocks = read("trajectory_metric_block_summary.tsv")
    retention_blocks = read("pocket_frame_retention_block_summary.tsv")
    mm_blocks = read("mmgbsa_delta_block_summary.tsv")
    mm_ts = read("mmgbsa_delta_energy_timeseries.tsv")
    late = pd.read_csv(AUDIT / "structural2_late_window_per_seed.csv")

    # Panel b: paired within-seed Rg change from the seed's 0-20 ns block.
    rg = metric_blocks[metric_blocks["metric"] == "complex_heavy_rg_nm"][
        ["complex", "replicate", "block", "mean"]
    ].copy()
    rg["time_mid_ns"] = rg["block"].map(BLOCK_MID_20)
    rg["baseline"] = rg.groupby(["complex", "replicate"])["mean"].transform(
        lambda s: s.iloc[0]
    )
    rg["delta_rg_nm"] = rg["mean"] - rg["baseline"]

    # Panel c: dynamic retention relative to each trajectory's frame-0 contact set.
    retention = retention_blocks[
        ["complex", "replicate", "block", "mean_retained_fraction_vs_frame0", "frame0_contact_set_size"]
    ].copy()
    retention["time_mid_ns"] = retention["block"].map(BLOCK_MID_20)

    # Panel d: within-seed TOTAL change, avoiding cross-complex affinity ranking.
    total = mm_blocks[mm_blocks["term"] == "TOTAL"][
        ["complex", "replicate", "block", "mean_kcal_mol"]
    ].copy()
    total["time_mid_ns"] = total["block"].map(BLOCK_MID_10)
    total["baseline"] = total.groupby(["complex", "replicate"])["mean_kcal_mol"].transform(
        lambda s: s.iloc[0]
    )
    total["delta_total_kcal_mol"] = total["mean_kcal_mol"] - total["baseline"]

    # Panels e-f: exact per-seed 50-100 ns means from all 201 saved frames.
    terms = ["EEL", "EGB", "VDWAALS", "ESURF"]
    energy = (
        mm_ts.groupby(["complex", "replicate"], as_index=False)[terms].mean()
        .melt(id_vars=["complex", "replicate"], var_name="term", value_name="mean_kcal_mol")
    )

    # Figure-specific source data preserve every seed-level value displayed.
    late.to_csv(SOURCE / "SupplementaryFigureS5_panel_a_late_RMSD.csv", index=False)
    rg.to_csv(SOURCE / "SupplementaryFigureS5_panel_b_delta_Rg.csv", index=False)
    retention.to_csv(SOURCE / "SupplementaryFigureS5_panel_c_pocket_retention.csv", index=False)
    total.to_csv(SOURCE / "SupplementaryFigureS5_panel_d_MMGBSA_delta_total.csv", index=False)
    energy.to_csv(SOURCE / "SupplementaryFigureS5_panels_e_f_energy_decomposition.csv", index=False)

    # BMC full-page figure: 170 x 200 mm; title and legend remain in manuscript text.
    fig = plt.figure(figsize=(6.6929, 7.8740), facecolor="white")
    grid = GridSpec(4, 2, figure=fig, height_ratios=[1.22, 1.0, 1.0, 1.08],
                    hspace=0.40, wspace=0.30)

    ax_a = fig.add_subplot(grid[0, :])
    draw_panel_a(ax_a, late)

    ax_b = fig.add_subplot(grid[1, 0])
    panel_label(ax_b, "B", x=-0.055, y=1.06)
    draw_seed_time_series(ax_b, rg, "delta_rg_nm", "time_mid_ns",
                          "Change in complex R$_g$ (nm)", zero_line=True, legend=True)
    ax_b.set_xticks([10, 30, 50, 70, 90], ["0–20", "20–40", "40–60", "60–80", "80–100"])
    ax_b.set_xlabel("Production block (ns)")

    ax_c = fig.add_subplot(grid[1, 1])
    panel_label(ax_c, "C", x=-0.055, y=1.06)
    draw_seed_time_series(ax_c, retention, "mean_retained_fraction_vs_frame0", "time_mid_ns",
                          "Fraction of frame-0 contacts retained", zero_line=False, legend=False)
    ax_c.set_xticks([10, 30, 50, 70, 90], ["0–20", "20–40", "40–60", "60–80", "80–100"])
    ax_c.set_xlabel("Production block (ns)")
    ymin = max(0, retention["mean_retained_fraction_vs_frame0"].min() - 0.08)
    ax_c.set_ylim(ymin, 1.02)

    ax_d = fig.add_subplot(grid[2, :])
    panel_label(ax_d, "D", x=-0.035, y=1.06)
    draw_seed_time_series(ax_d, total, "delta_total_kcal_mol", "time_mid_ns",
                          "Change in MM-GBSA total (kcal mol$^{-1}$)", zero_line=True, legend=False, band=False)
    ax_d.set_xticks([55, 65, 75, 85, 95], ["50–60", "60–70", "70–80", "80–90", "90–100"])
    ax_d.set_xlabel("MM-GBSA block (ns)")
    ax_e = fig.add_subplot(grid[3, 0])
    draw_decomposition(ax_e, energy, ["EEL", "EGB"], "E",
                       "Mean energy component, 50–100 ns (kcal mol$^{-1}$)")

    ax_f = fig.add_subplot(grid[3, 1])
    draw_decomposition(ax_f, energy, ["VDWAALS", "ESURF"], "F",
                       "Mean energy component, 50–100 ns (kcal mol$^{-1}$)")

    fig.subplots_adjust(left=0.11, right=0.985, top=0.985, bottom=0.07)

    fig.savefig(OUT.with_suffix(".svg"))
    fig.savefig(OUT.with_suffix(".pdf"))
    fig.savefig(OUT.with_suffix(".tiff"), dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(OUT.with_suffix(".png"), dpi=300)
    plt.close(fig)

    shutil.copy2(AUDIT / "structural2_local_audit_checks.csv",
                 SOURCE / "SupplementaryFigureS5_audit_checks.csv")


if __name__ == "__main__":
    main()
