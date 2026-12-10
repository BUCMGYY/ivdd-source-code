#!/usr/bin/env python3
"""Draw Supplementary Figure S3 from frozen benchmark source tables only."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from forest_plot_style import draw_ci, shade_rows, style_forest_axis

ROOT = Path(__file__).resolve().parents[1]
IN = ROOT / "input_data"
OUT = ROOT / "figures"
SRC = OUT / "source_data"
SRC.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "font.size": 7,
    "axes.titlesize": 8,
    "axes.labelsize": 7,
    "xtick.labelsize": 6,
    "ytick.labelsize": 6,
    "legend.fontsize": 6,
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "savefig.facecolor": "white",
})

COL = {"165722": "#B24A3A", "244889": "#3F79A8", "M1": "#6F3C8E",
       "B2": "#7A7A7A", "null": "#D8D8D8", "accent": "#2D8A72"}


def label_panel(ax, letter, title):
    ax.set_title(rf"$\bf{{{letter.upper()}}}$  {title}", loc="left", pad=6,
                 fontsize=7.5, fontweight="bold")


def shift_left(ax, amount=0.03):
    """Move a left-column axis without changing its plotting width."""
    pos = ax.get_position()
    ax.set_position([pos.x0 - amount, pos.y0, pos.width, pos.height])


def save_all(fig, stem):
    fig.savefig(OUT / f"{stem}.svg")
    fig.savefig(OUT / f"{stem}.pdf")
    fig.savefig(OUT / f"{stem}.png", dpi=300)
    fig.savefig(OUT / f"{stem}.tiff", dpi=600,
                pil_kwargs={"compression": "tiff_lzw"})


metrics = pd.read_csv(IN / "benchmark_primary_metrics.csv")
topk = pd.read_csv(IN / "benchmark_topk.csv")
topk_family_c = pd.read_csv(IN / "family_c_pooled_m1_topk.csv")
common = pd.read_csv(IN / "benchmark_M1_vs_B2_common_universe.csv")

fig = plt.figure(figsize=(6.6929, 8.0709), constrained_layout=False)  # 170 × 205 mm
outer = fig.add_gridspec(4, 2, height_ratios=[2.35, 1.72, 1.78, 1.72],
                         hspace=0.62, wspace=0.28)
# The long labels in panel a still fit at this margin; the smaller left margin
# removes the unnecessary gutter that previously displaced panels b–e.
fig.subplots_adjust(left=0.145, right=0.94, bottom=0.065, top=0.975)

# a — Family-A heatmap with explicit NE cells
axb = fig.add_subplot(outer[0, :])
fam = metrics[(metrics.status == "EVALUATED") & (metrics.multiplicity_family == "A")].copy()
fam["method"] = fam.model.map({"M1_scTenifoldKnk": "scTenifoldKnk", "B2_coexpression": "Coexpression"})
fam["row"] = fam.apply(lambda r: f"{r['method']}\n{r.virtual_dataset} · {r.target}", axis=1)
fam["outcome"] = fam.apply(
    lambda r: "GSE269159\nTRPV4–GSK205" if r.target == "TRPV4" else
              ("GSE269159\nPIEZO1–siRNA" if r.observed_dataset == "GSE269159" else
               "GSE216445\nPIEZO1–shRNA/stretch"), axis=1)
row_order = [f"{m}\n{ds} · {tg}" for m in ("scTenifoldKnk", "Coexpression")
             for ds in ("GSE165722", "GSE244889") for tg in ("TRPV4", "PIEZO1")]
row_short = [f"{ds} · {tg}" for _m in ("scTenifoldKnk", "Coexpression")
             for ds in ("GSE165722", "GSE244889") for tg in ("TRPV4", "PIEZO1")]
col_order = ["GSE269159\nTRPV4–GSK205", "GSE269159\nPIEZO1–siRNA",
             "GSE216445\nPIEZO1–shRNA/stretch"]
piv = fam.pivot(index="row", columns="outcome", values="primary_value").reindex(row_order).reindex(columns=col_order)
fam.to_csv(SRC / "V2b_family_A_primary_rows.csv", index=False)
arr = np.ma.masked_invalid(piv.to_numpy(float))
cmap = mpl.colormaps["RdBu_r"].copy(); cmap.set_bad("#E5E5E5")
vmax = max(0.18, float(np.nanmax(np.abs(piv.to_numpy(float)))))
im = axb.imshow(arr, cmap=cmap, vmin=-vmax, vmax=vmax, aspect="auto")
axb.set_xticks(range(len(col_order)), col_order)
axb.set_yticks(range(len(row_order)), row_short)
axb.axhline(3.5, color="white", lw=2.0)
axb.add_patch(Rectangle((-0.75, -0.48), 0.13, 3.96, fc="#E8DDF0", ec="none",
                        clip_on=False, zorder=3))
axb.add_patch(Rectangle((-0.75, 3.52), 0.13, 3.96, fc="#E2E2E2", ec="none",
                        clip_on=False, zorder=3))
axb.text(-0.685, 1.5, "scTenifoldKnk",
         rotation=90, ha="center", va="center", fontsize=5.7, fontweight="bold",
         color=COL["M1"], clip_on=False)
axb.text(-0.685, 5.5, "Coexpression",
         rotation=90, ha="center", va="center", fontsize=5.7, fontweight="bold",
         color=COL["B2"], clip_on=False)
axb.set_xlim(-0.78, len(col_order) - 0.5)
for i in range(arr.shape[0]):
    for j in range(arr.shape[1]):
        if arr.mask[i, j]:
            axb.text(j, i, "Not evaluable", ha="center", va="center", fontsize=5.2, color="#777777")
        else:
            val = float(arr[i, j])
            axb.text(j, i, f"{val:+.3f}", ha="center", va="center", fontsize=6.1,
                     color="white" if abs(val) > vmax * 0.58 else "#222222")
cbar = fig.colorbar(im, ax=axb, fraction=0.018, pad=0.018)
cbar.set_label("Spearman correlation with\nobserved effect magnitude", fontsize=6)
cbar.ax.tick_params(labelsize=5.5)
label_panel(axb, "a", "Primary genome-wide rank concordance")

# b — TRPV4 by timepoint with CIs
axc = fig.add_subplot(outer[1, 0])
trp = metrics[(metrics.model == "M1_scTenifoldKnk") & (metrics.target == "TRPV4") &
              (metrics.run_mode == "pooled") & (metrics.seed.astype(str) == "20260816") &
              (metrics.observed_dataset == "GSE269159")].copy()
trp["time"] = np.select([trp.contrast.str.contains("joint", regex=False),
                          trp.contrast.str.contains("[t3]", regex=False),
                          trp.contrast.str.contains("[t9]", regex=False)],
                         ["joint", "t3", "t9"], default="other")
trp = trp[trp.time != "other"]
trp[["virtual_dataset", "time", "primary_value", "ci95_low", "ci95_high",
     "n_universe", "n_observed_FDR_sig", "empirical_p_one_sided"]].to_csv(
         SRC / "V2c_TRPV4_timepoints_with_CI.csv", index=False)
time_order = ["joint", "t3", "t9"]
for di, ds in enumerate(("GSE165722", "GSE244889")):
    sub = trp[trp.virtual_dataset == ds].set_index("time").reindex(time_order)
    x = np.arange(3) + (-0.10 if di == 0 else 0.10)
    color = COL["165722"] if di == 0 else COL["244889"]
    axc.errorbar(x, sub.primary_value,
                 yerr=[sub.primary_value - sub.ci95_low, sub.ci95_high - sub.primary_value],
                 fmt="o", color=color, ms=4.5, capsize=2.2, lw=1.0, label=ds)
axc.axhline(0, color="#555555", lw=0.7)
axc.set_xticks(range(3), ["Combined\nprimary", "3 h\nsensitivity", "9 h\nsensitivity"])
axc.set_ylabel("Spearman ρ")
axc.set_ylim(min(-0.08, trp.ci95_low.min() - 0.02), max(0.10, trp.ci95_high.max() + 0.02))
axc.legend(loc="upper center", bbox_to_anchor=(0.50, -0.23), ncol=2)
label_panel(axc, "b", "Time-stratified concordance for TRPV4 perturbation")
shift_left(axc)

# c — PIEZO1 source-specific forest
axd = fig.add_subplot(outer[1, 1])
pie = metrics[(metrics.model == "M1_scTenifoldKnk") & (metrics.target == "PIEZO1") &
              (metrics.run_mode == "pooled") & (metrics.seed.astype(str) == "20260816") &
              (metrics.contrast_role == "primary")].copy()
pie["label"] = pie.apply(lambda r: f"{r.virtual_dataset} → {r.observed_dataset}", axis=1)
pie[["virtual_dataset", "observed_dataset", "label", "primary_value", "ci95_low", "ci95_high",
     "p_BH_family_A", "n_universe", "n_observed_FDR_sig", "evidence_scope"]].to_csv(
         SRC / "V2d_PIEZO1_source_forest.csv", index=False)
pie["observed_order"] = pd.Categorical(pie.observed_dataset,
                                        categories=["GSE269159", "GSE216445"], ordered=True)
pie["virtual_order"] = pd.Categorical(pie.virtual_dataset,
                                       categories=["GSE165722", "GSE244889"], ordered=True)
pie = pie.sort_values(["observed_order", "virtual_order"])
observed_y = {"GSE269159": 1.0, "GSE216445": 0.0}
virtual_offset = {"GSE165722": 0.11, "GSE244889": -0.11}
y = np.array([observed_y[row.observed_dataset] + virtual_offset[row.virtual_dataset]
              for row in pie.itertuples()])
shade_rows(axd, [1.0, 0.0])
fdr_x = max(0.22, pie.ci95_high.max() + 0.018)
for yi, row in zip(y, pie.itertuples()):
    color = COL["165722"] if row.virtual_dataset == "GSE165722" else COL["244889"]
    draw_ci(axd, yi, row.primary_value, row.ci95_low, row.ci95_high, color)
    fdr = "NA" if pd.isna(row.p_BH_family_A) else f"{row.p_BH_family_A:.3g}"
    axd.text(fdr_x, yi, f"FDR {fdr}", va="center", fontsize=5.6)
axd.text(fdr_x, 1.43, "BH-adjusted FDR", va="center", fontsize=5.2,
         fontweight="bold")
axd.axhline(0.5, color="#C9CED3", lw=0.65, zorder=1)
axd.set_yticks([1.0, 0.0], ["GSE269159", "GSE216445"])
axd.set_ylabel("Observed dataset")
axd.scatter([-0.075, 0.025], [1.43, 1.43], s=16,
            color=[COL["165722"], COL["244889"]], edgecolor="white",
            linewidth=0.35, zorder=3)
axd.text(-0.065, 1.43, "GSE165722", ha="left", va="center", fontsize=5.0,
         color=COL["165722"], fontweight="bold")
axd.text(0.035, 1.43, "GSE244889", ha="left", va="center", fontsize=5.0,
         color=COL["244889"], fontweight="bold")
axd.set_xlabel("Spearman ρ")
axd.set_xlim(min(-0.10, pie.ci95_low.min() - 0.02), max(0.28, pie.ci95_high.max() + 0.08))
axd.set_ylim(-0.42, 1.62)
style_forest_axis(axd)
label_panel(axd, "c", "PIEZO1 concordance by dataset")

# d/e — target-specific top-K curves as two independent evidence panels
eg = outer[2, :].subgridspec(1, 2, wspace=0.22)
axe1 = fig.add_subplot(eg[0, 0]); axe2 = fig.add_subplot(eg[0, 1])
ks = topk_family_c.copy()
if len(ks) != 24 or "p_BH_family_C" not in ks.columns:
    raise ValueError("Panel V2e requires the 24-row independently BH-adjusted Family-C table")
ks.to_csv(SRC / "V2e_topK_primary_curves.csv", index=False)
for ax, target in ((axe1, "TRPV4"), (axe2, "PIEZO1")):
    subset = ks[ks.target == target]
    if not (subset.K > 0).all():
        raise ValueError("Top-K log axis requires strictly positive K")
    for (vds, ods), grp in subset.groupby(["virtual_dataset", "observed_dataset"]):
        grp = grp.sort_values("K")
        color = COL["165722"] if vds == "GSE165722" else COL["244889"]
        ls = "-" if ods == "GSE269159" else "--"
        label = f"{vds} / {ods}"
        ax.plot(grp.K, grp.overlap, marker="o", ms=3.2, lw=1.0, color=color, ls=ls, label=label)
        ax.fill_between(grp.K, grp.permutation_p2_5, grp.permutation_p97_5,
                        color=color, alpha=0.10, linewidth=0)
        significant = grp[grp.p_BH_family_C < 0.05]
        if len(significant):
            ax.scatter(significant.K, significant.overlap, marker="*", s=42,
                       facecolor="#F2B134", edgecolor="#4A3210", linewidth=0.45, zorder=5)
    ax.set_xscale("log")
    ax.set_xticks([50, 100, 200, 500], [50, 100, 200, 500])
    ax.set_xlabel("K"); ax.set_ylabel("Observed top-K overlap")
    legend = ax.legend(loc="upper left", fontsize=5.5, title="Virtual / observed datasets")
    legend.get_title().set_fontsize(5.3)
axe2.text(1.0, -0.23, "Gold star: BH-adjusted P<0.05",
          transform=axe2.transAxes, ha="right", va="top", fontsize=5.2, color="#6B3D2E")
label_panel(axe1, "d", "Top-K overlap for TRPV4 perturbation")
label_panel(axe2, "e", "Top-K overlap for PIEZO1 perturbation")
shift_left(axe1)

# f — paired slope/dumbbell comparison adapted from the provided Prism template
axf = fig.add_subplot(outer[3, :])
wide = common.pivot_table(index=["virtual_dataset", "target", "observed_dataset", "contrast",
                                 "n_common_universe"], columns="model", values="spearman").reset_index()
wide["label"] = wide.apply(
    lambda r: f"{r.virtual_dataset} → {r.observed_dataset} · {r.target}\n"
              f"n={int(r.n_common_universe):,}", axis=1)
wide["M1_minus_B2"] = wide.M1 - wide.B2
wide.to_csv(SRC / "V2f_M1_vs_B2_strict_common_universe.csv", index=False)
group_order = [("PIEZO1", "GSE216445"), ("PIEZO1", "GSE269159"),
               ("TRPV4", "GSE269159")]
wide["group_key"] = list(zip(wide.target, wide.observed_dataset))
wide["group_order"] = wide.group_key.map({key: idx for idx, key in enumerate(group_order)})
wide["virtual_order"] = wide.virtual_dataset.map({"GSE165722": 0, "GSE244889": 1})
wide = wide.sort_values(["group_order", "virtual_order"]).reset_index(drop=True)
centres = np.array([0.0, 1.18, 2.36])
method_dx = 0.17
group_fill = ["#F5F1F7", "#F6F7F8", "#F2F5F7"]
method_ticks, method_labels = [], []
for gi, (target, observed) in enumerate(group_order):
    centre = centres[gi]
    axf.axvspan(centre - 0.48, centre + 0.48, color=group_fill[gi], zorder=0)
    axf.text(centre, 0.180, f"{observed} · {target}", ha="center", va="top",
             fontsize=5.5, fontweight="bold", color="#3F4650")
    sub = wide[(wide.target == target) & (wide.observed_dataset == observed)]
    for row in sub.itertuples():
        color = COL["165722"] if row.virtual_dataset == "GSE165722" else COL["244889"]
        xb, xm = centre - method_dx, centre + method_dx
        axf.plot([xb, xm], [row.B2, row.M1], color=color, lw=1.15,
                 alpha=0.78, zorder=2)
        axf.scatter(xb, row.B2, s=28, facecolor="white", edgecolor=color,
                    linewidth=1.05, zorder=3)
        axf.scatter(xm, row.M1, s=31, facecolor=color, edgecolor="white",
                    linewidth=0.45, zorder=4)
        label_dy = 0.006 if row.virtual_dataset == "GSE165722" else -0.007
        axf.text(xm + 0.026, row.M1 + label_dy,
                 f"{int(row.n_common_universe):,} genes",
                 ha="left", va="center", fontsize=5.0, color=color)
    method_ticks.extend([centre - method_dx, centre + method_dx])
    method_labels.extend(["Coexpression", "scTenifoldKnk"])
axf.axhline(0, color="#5A5A5A", lw=0.75, ls=(0, (3, 2)), zorder=1)
axf.set_xticks(method_ticks, method_labels, rotation=24, ha="right", rotation_mode="anchor")
axf.set_ylabel("Spearman ρ")
axf.set_xlim(centres[0] - 0.55, centres[-1] + 0.60)
axf.set_ylim(-0.035, 0.188)
axf.yaxis.grid(True, color="#D8DCE1", lw=0.55, alpha=0.85)
axf.set_axisbelow(True)
axf.legend(handles=[Line2D([0], [0], marker="o", color=COL["165722"],
                           markerfacecolor=COL["165722"], label="GSE165722"),
                    Line2D([0], [0], marker="o", color=COL["244889"],
                           markerfacecolor=COL["244889"], label="GSE244889")],
           loc="lower right", bbox_to_anchor=(1.0, 1.17), ncol=2, borderaxespad=0)
label_panel(axf, "f", "Model performance relative to the coexpression baseline")

save_all(fig, "Supplementary_Figure_S3_virtual_to_real_benchmark")
plt.close(fig)

print(json.dumps({"status": "OK", "figure": "S3", "output": str(OUT),
                  "source_files": sorted(p.name for p in SRC.glob("V2*.csv"))}, indent=2))
