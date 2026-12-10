#!/usr/bin/env python3
"""Build Figure 4 from frozen, local source-data only.

This standalone script intentionally excludes every retired classifier branch.
It does not recompute clusters, differential expression or meta-analysis.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from forest_plot_style import color_ticklabels, draw_ci, shade_rows, style_forest_axis


ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
SRC = FIG / "source_data"

COLORS = {
    "ink": "#222222",
    "neutral": "#D9D9D9",
    "nondeg": "#2B8CBE",
    "deg": "#D95F59",
    "shared": "#6A51A3",
    "light_violet": "#DADAEB",
    "np": "#238B45",
    "ecm": "#D95F59",
    "mech": "#6A51A3",
}

MODULES = {
    "NP identity": ["ACAN", "COL2A1", "SOX9"],
    "Matrix remodelling": ["COL1A2", "COL3A1", "CTHRC1", "TGFBI", "FN1"],
    "Mechanosensors": ["ITGB1", "PIEZO1", "TRPV4", "YAP1", "WWTR1"],
}

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "font.size": 7,
        "axes.titlesize": 7.5,
        "axes.titleweight": "bold",
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "axes.linewidth": 0.8,
        "legend.frameon": False,
    }
)


def panel_label(ax: plt.Axes, letter: str) -> None:
    ax.text(-0.14, 1.08, letter.upper(), transform=ax.transAxes, fontsize=10,
            fontweight="bold", va="top")


def quiet_axes(ax: plt.Axes, keep: str = "both") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if keep == "x":
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", left=False)
    elif keep == "y":
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(axis="x", bottom=False)


def save(fig: plt.Figure) -> None:
    stem = FIG / "Figure4_donor_level_cell_state"
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".tiff"), dpi=600, bbox_inches="tight",
                pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    umap = pd.read_csv(SRC / "Figure4_umap_meta.csv", index_col=0)
    markers = pd.read_csv(SRC / "Figure4_three_module_dotplot.csv")
    donors = pd.read_csv(SRC / "Figure4_donor_state_fraction.csv")
    effects = pd.read_csv(SRC / "Figure4_donor_effects.csv")
    meta = pd.read_csv(SRC / "Figure4_meta_analysis.csv")

    fig = plt.figure(figsize=(6.6929, 6.4961))  # 170 × 165 mm
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.1], height_ratios=[1.05, 1.0], hspace=0.50, wspace=0.36)

    ax = fig.add_subplot(gs[0, 0])
    state = umap["leiden"].astype(str).eq("8")
    ax.scatter(umap.loc[~state, "UMAP1"], umap.loc[~state, "UMAP2"], s=1.2, c=COLORS["neutral"], linewidth=0, alpha=0.65, rasterized=True)
    ax.scatter(umap.loc[state, "UMAP1"], umap.loc[state, "UMAP2"], s=2.4, c=COLORS["deg"], linewidth=0, alpha=0.90, rasterized=True)
    ax.text(float(umap.loc[state, "UMAP1"].median()), float(umap.loc[state, "UMAP2"].median()), "matrix-remodelling\nNP state", ha="center", va="center", fontsize=6, fontweight="bold", color="white", bbox={"boxstyle": "round,pad=0.18", "fc": COLORS["deg"], "ec": "white", "lw": 0.5})
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("UMAP1")
    ax.set_ylabel("UMAP2")
    ax.set_title("UMAP representation of GSE199866 NP cells", loc="left")
    panel_label(ax, "a")
    for spine in ax.spines.values():
        spine.set_visible(False)

    ax = fig.add_subplot(gs[0, 1])
    genes = [gene for members in MODULES.values() for gene in members]
    y_map = {gene: len(genes) - 1 - i for i, gene in enumerate(genes)}
    norm = Normalize(vmin=0, vmax=float(markers["mean_log_expression"].max()))
    cmap = mpl.colormaps["OrRd"]
    for x, group in enumerate(["Other cells", "Cluster 8"]):
        sub = markers[markers["group"].eq(group)].set_index("gene").loc[genes]
        ys = np.array([y_map[g] for g in genes])
        ax.scatter(np.full(len(genes), x), ys, s=8 + sub["pct_detected"].to_numpy() * 0.70, c=cmap(norm(sub["mean_log_expression"].to_numpy())), edgecolor=COLORS["ink"], linewidth=0.35)
    ax.set_xlim(-0.5, 2.25)
    ax.set_xticks([0, 1], ["Other cells", "Remodelling state"])
    ax.set_yticks([y_map[g] for g in genes], genes)
    separators = [len(MODULES["Mechanosensors"]) - 0.5, len(MODULES["Mechanosensors"]) + len(MODULES["Matrix remodelling"]) - 0.5]
    for sep in separators:
        ax.axhline(sep, color="#D8D8D8", lw=0.7)
    module_colors = {"NP identity": COLORS["np"], "Matrix remodelling": COLORS["ecm"], "Mechanosensors": COLORS["mech"]}
    display = {"NP identity": "NP\nidentity", "Matrix remodelling": "Matrix\nremodelling", "Mechanosensors": "Mechano-\nsensors"}
    cursor = len(genes) - 1
    for module, members in MODULES.items():
        ax.text(1.73, cursor - (len(members) - 1) / 2, display[module], ha="center", va="center", fontsize=5.1, color=module_colors[module], fontweight="bold")
        cursor -= len(members)
    cbar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, fraction=0.045, pad=0.02)
    cbar.set_label("Mean log expression", fontsize=5.5)
    handles = [ax.scatter([], [], s=8 + p * 0.70, facecolor="white", edgecolor=COLORS["ink"], linewidth=0.5, label=f"{p}%") for p in (25, 50, 75)]
    ax.legend(handles=handles, title="Detected", loc="lower center", bbox_to_anchor=(0.50, -0.24), ncol=3, fontsize=5.0, title_fontsize=5.2, handletextpad=0.2, columnspacing=0.6)
    ax.set_title("Expression of prespecified NP-state markers", loc="left")
    panel_label(ax, "b")
    quiet_axes(ax)

    ax = fig.add_subplot(gs[1, 0])
    datasets = ["GSE165722", "GSE244889"]
    for i, dataset in enumerate(datasets):
        ds = donors[donors["dataset"].eq(dataset)]
        for group, offset, color in [("non_degenerate", -0.14, COLORS["nondeg"]), ("degenerate", 0.14, COLORS["deg"])]:
            sub = ds[ds["degen"].eq(group)]
            jitter = np.linspace(-0.035, 0.035, len(sub)) if len(sub) > 1 else np.array([0.0])
            xs = i + offset + jitter
            ax.scatter(xs, sub["prop_in_state"], s=34, facecolor="white", edgecolor=color, linewidth=1.2, zorder=3)
            if len(sub):
                mean = float(sub["prop_in_state"].mean())
                ax.plot([i + offset - 0.07, i + offset + 0.07], [mean, mean], color=color, lw=2)
    ax.set_xticks([0, 1], datasets)
    ax.set_ylabel("Per-donor state proportion")
    ax.set_ylim(-0.025, 0.58)
    ax.set_title("Donor-level NP-state proportions", loc="left")
    ax.legend(handles=[Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor=COLORS["nondeg"], label="Non-degenerate"), Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor=COLORS["deg"], label="Degenerate")], loc="upper right")
    panel_label(ax, "c")
    quiet_axes(ax)

    ax = fig.add_subplot(gs[1, 1])
    studies = effects[effects["dataset"].isin(["GSE165722 (with Sample2)", "GSE244889"])].copy()
    studies["label"] = studies["dataset"].replace({"GSE165722 (with Sample2)": "GSE165722"})
    studies = studies.iloc[::-1].reset_index(drop=True)
    ys = np.arange(len(studies)) + 1
    shade_rows(ax, [2, 1, 0])
    for i, row in studies.iterrows():
        draw_ci(ax, ys[i], row.cohen_d, row.ci_lo, row.ci_hi, COLORS["shared"],
                open_marker=True)
        ax.text(8.1, ys[i], f"{row.cohen_d:.2f} [{row.ci_lo:.2f}, {row.ci_hi:.2f}]", va="center", fontsize=5.6)
    primary = meta[meta["analysis"].str.startswith("PRIMARY")].iloc[0]
    draw_ci(ax, 0, primary.pooled_d, primary.ci_lo, primary.ci_hi, COLORS["shared"],
            pooled=True, cap_height=0.09)
    ax.axhline(0.50, color="#C9CED3", lw=0.55, zorder=1)
    ax.text(8.1, 0, f"{primary.pooled_d:.2f} [{primary.ci_lo:.2f}, {primary.ci_hi:.2f}]", va="center", fontsize=5.6, fontweight="bold")
    ax.set_yticks([0, 1, 2], ["Random effects", *studies["label"].tolist()])
    color_ticklabels(ax, [COLORS["shared"]] * 3, bold_indices=[0])
    ax.set_xlim(-2.2, 13.3)
    ax.set_xlabel("Cohen's d (degenerate − non-degenerate)")
    ax.set_title("Random-effects meta-analysis", loc="left")
    ax.text(8.1, 2.48, "Cohen's d (95% CI)", va="bottom", fontsize=5.2,
            fontweight="bold", color=COLORS["ink"])
    panel_label(ax, "d")
    style_forest_axis(ax)

    save(fig)


if __name__ == "__main__":
    main()
