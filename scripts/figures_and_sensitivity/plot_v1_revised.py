#!/usr/bin/env python3
"""Draw Supplementary Figure S2 from frozen network source tables only."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from scipy.stats import t as student_t

from forest_plot_style import shade_rows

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

COL = {
    "state": "#B24A3A",
    "other": "#5A8DB8",
    "gse165722": "#B24A3A",
    "gse244889": "#3F79A8",
    "np_identity": "#5A8DB8",
    "core": "#7A3E9D",
    "matrix": "#2D8A72",
    "mech": "#D18A2E",
    "neutral": "#6B6B6B",
    "light": "#D9D9D9",
}

EXPRESSION_CMAP = mpl.colors.LinearSegmentedColormap.from_list(
    "expression_blue", ["#F5F7F8", "#CBDCE9", "#79A7C7", "#1D5D8A"]
)


def label_panel(ax, letter, title):
    ax.set_title(rf"$\bf{{{letter.upper()}}}$  {title}", loc="left", pad=6,
                 fontsize=7.5, fontweight="bold")


def save_all(fig, stem):
    fig.savefig(OUT / f"{stem}.svg")
    fig.savefig(OUT / f"{stem}.pdf")
    fig.savefig(OUT / f"{stem}.png", dpi=300)
    fig.savefig(OUT / f"{stem}.tiff", dpi=600,
                pil_kwargs={"compression": "tiff_lzw"})


def donor_mean_t_ci(values):
    values = np.asarray(values, float)
    if len(values) == 1:
        return values[0], values[0], values[0]
    mean = float(values.mean())
    half = float(student_t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values)))
    return mean, max(0.0, mean - half), min(1.0, mean + half)


fig = plt.figure(figsize=(6.6929, 8.8583), constrained_layout=False)
outer = fig.add_gridspec(
    4, 2, height_ratios=[1.25, 2.55, 2.35, 1.65], width_ratios=[1.12, 0.88],
    hspace=0.52, wspace=0.34,
)
# Reserve enough headroom for the panel-A and panel-D titles.  At 0.985 the
# 6-pt title padding placed the glyph tops outside the fixed export canvas.
fig.subplots_adjust(left=0.10, right=0.96, bottom=0.055, top=0.965)

# a — cohort/donor/state composition
axa = fig.add_subplot(outer[0, 0])
flow = pd.read_csv(IN / "V1a_dataset_donor_state_flow.csv")
flow.to_csv(SRC / "V1a_cohort_donor_state_composition.csv", index=False)
datasets = ["GSE165722", "GSE244889"]
groups = ["matrix_remodelling", "other_NP"]
bar_w = 0.34
for di, ds in enumerate(datasets):
    for gi, grp in enumerate(groups):
        sub = flow[(flow.dataset == ds) & (flow.cell_group == grp)].sort_values("donor")
        x = di + (gi - 0.5) * bar_w
        bottom = 0
        color = COL["state"] if grp == "matrix_remodelling" else COL["other"]
        for row in sub.itertuples():
            axa.bar(x, row.n_cells, bottom=bottom, width=bar_w * 0.86, color=color,
                    edgecolor="white", linewidth=0.45)
            bottom += row.n_cells
        axa.text(x, bottom + max(flow.n_cells.sum() * 0.008, 70),
                 f"{int(bottom):,}\n{len(sub)} donors", ha="center", va="bottom", fontsize=5.7)
axa.set_xticks(range(2), ["GSE165722", "GSE244889"])
axa.set_ylabel("NP cells (donor segments)")
axa.set_ylim(0, flow.groupby(["dataset", "cell_group"]).n_cells.sum().max() * 1.18)
axa.legend(handles=[Rectangle((0, 0), 1, 1, fc=COL["state"]),
                    Rectangle((0, 0), 1, 1, fc=COL["other"])],
           labels=["Matrix-remodelling", "Other NP"], loc="upper left", ncol=2,
           handlelength=1.2, columnspacing=1.2)
label_panel(axa, "a", "Single-cell cohort and NP-state composition")

# d — observed coherence against matched-null interval
axd = fig.add_subplot(outer[0, 1])
st = pd.read_csv(IN / "V1d_coherence_vs_null.csv")
nu = pd.read_csv(IN / "random_module_nulls.csv")
st = st[(st.statistic == "within_module_coherence") &
        st.analysis_role.str.startswith("seed_aggregated")].copy()
order = [
    ("GSE165722", "matrix_remodelling"), ("GSE165722", "other_NP"),
    ("GSE244889", "matrix_remodelling"), ("GSE244889", "other_NP"),
]
rows = []
for ds, grp in order:
    row = st[(st.dataset == ds) & (st.cell_group == grp)].iloc[0]
    vals = nu[(nu.analysis_id == row.analysis_id) & (nu.hypothesis == "H1.1")].value.to_numpy()
    rows.append({"dataset": ds, "cell_group": grp, "observed": row.observed,
                 "null_median": np.median(vals), "null_q025": np.percentile(vals, 2.5),
                 "null_q975": np.percentile(vals, 97.5), "p_one_sided": row.p_one_sided,
                 "p_BH_family_B": row.p_BH_family_B})
dsrc = pd.DataFrame(rows)
dsrc.to_csv(SRC / "V1d_coherence_null_intervals.csv", index=False)
y = np.arange(len(dsrc))[::-1]
shade_rows(axd, y)
for yi, row in zip(y, dsrc.itertuples()):
    axd.hlines(yi, row.null_q025, row.null_q975, color="#B8BDC2", lw=4.5, zorder=1)
    axd.vlines([row.null_q025, row.null_q975], yi - 0.08, yi + 0.08,
               color="#8F959A", lw=0.8, zorder=2)
    axd.scatter(row.null_median, yi, color="white", edgecolor="#666666", s=18, zorder=2)
    color = COL["state"] if row.cell_group == "matrix_remodelling" else COL["other"]
    axd.scatter(row.observed, yi, marker="D", color=color, edgecolor="white", linewidth=0.35,
                s=28, zorder=3)
plot_min = min(dsrc.null_q025.min(), dsrc.observed.min())
plot_max = max(dsrc.null_q975.max(), dsrc.observed.max())
span = plot_max - plot_min
separator_x = plot_max + 0.06 * span
fdr_x = plot_max + 0.11 * span
for yi, row in zip(y, dsrc.itertuples()):
    fdr_text = "—" if pd.isna(row.p_BH_family_B) else f"{row.p_BH_family_B:.3g}"
    axd.text(fdr_x, yi, fdr_text, ha="left", va="center", fontsize=5.1)
axd.axhline(1.5, color="#C9CED3", lw=0.65, zorder=1)
axd.axvline(separator_x, color="#C9CED3", lw=0.55, zorder=1)
axd.set_yticks(y, ["GSE165722 · state", "GSE165722 · other NP",
                   "GSE244889 · state", "GSE244889 · other NP"])
axd.text(fdr_x, 3.62, "BH-adjusted\nP value", ha="left", va="center", fontsize=5.0,
         fontweight="bold", linespacing=1.0)
key_x = plot_min + 0.02 * span
axd.hlines(3.62, key_x, key_x + 0.16 * span, color="#B8BDC2", lw=4.5)
axd.scatter(key_x + 0.08 * span, 3.62, color="white", edgecolor="#666666", s=15, zorder=3)
axd.text(key_x + 0.19 * span, 3.62, "Matched null", va="center", fontsize=5.0)
obs_key_x = key_x + 0.55 * span
axd.scatter(obs_key_x, 3.62, marker="D", color=COL["state"], edgecolor="white",
            linewidth=0.35, s=24, zorder=3)
axd.text(obs_key_x + 0.05 * span, 3.62, "Observed", va="center", fontsize=5.0)
axd.set_xlabel("Reciprocal-mean network coherence")
axd.set_xlim(plot_min - 0.04 * span, plot_max + 0.55 * span)
axd.set_ylim(-0.48, 3.92)
axd.grid(axis="x", color="#DDE2E6", lw=0.45)
label_panel(axd, "d", "Candidate-set network coherence")

# b — four-condition gene-level bubble heatmap
axb = fig.add_subplot(outer[1, :])
dot = pd.read_csv(IN / "V1b_module_dotplot.csv")
dot.to_csv(SRC / "V1b_predeclared_module_dotplot.csv", index=False)
module_order = ["NP_identity", "Matrix_remodelling", "Mechanosensor_YAP_ECM"]
gene_order = []
module_bounds = []
for module in module_order:
    genes = sorted(dot.loc[dot.module == module, "gene"].unique())
    start = len(gene_order)
    gene_order.extend(genes)
    module_bounds.append((module, start, len(gene_order) - 1))
conditions = [
    ("GSE165722", "matrix_remodelling", "GSE165722\nstate"),
    ("GSE165722", "other_NP", "GSE165722\nother NP"),
    ("GSE244889", "matrix_remodelling", "GSE244889\nstate"),
    ("GSE244889", "other_NP", "GSE244889\nother NP"),
]
vmax = float(dot.mean_lognorm.quantile(0.95))
gene_module = {
    gene: module for module, lo, hi in module_bounds for gene in gene_order[lo:hi + 1]
}
module_edge = {
    "NP_identity": COL["np_identity"],
    "Matrix_remodelling": COL["matrix"],
    "Mechanosensor_YAP_ECM": COL["mech"],
}
for xi, (ds, grp, _) in enumerate(conditions):
    sub = dot[(dot.dataset == ds) & (dot.cell_group == grp)].set_index("gene").reindex(gene_order)
    vals = sub.mean_lognorm.to_numpy(float)
    det = sub.detection_fraction.to_numpy(float)
    axb.scatter(np.full(len(gene_order), xi), np.arange(len(gene_order)),
                s=10 + np.nan_to_num(det) * 75, c=vals, cmap=EXPRESSION_CMAP,
                vmin=0, vmax=vmax,
                edgecolors=[module_edge[gene_module[g]] for g in gene_order],
                linewidths=0.38)
for idx, (module, lo, hi) in enumerate(module_bounds):
    axb.axhspan(lo - 0.48, hi + 0.48, color=["#EAF2F8", "#EAF6F1", "#FBF2E3"][idx],
                zorder=0)
    if hi < len(gene_order) - 1:
        axb.axhline(hi + 0.5, color="white", lw=1.3)
axb.set_xlim(-0.55, 3.55)
axb.set_ylim(len(gene_order) - 0.4, -0.6)
axb.set_xticks(range(4), [x[2] for x in conditions])
axb.set_yticks(range(len(gene_order)), gene_order)
for tick, gene in zip(axb.get_yticklabels(), gene_order):
    tick.set_color(module_edge[gene_module[gene]])
axb.grid(axis="x", color="white", lw=0.8)
size_handles = [plt.scatter([], [], s=10 + f * 75, facecolor="white", edgecolor="#333333", lw=0.4)
                for f in (0.1, 0.5, 0.9)]
leg = axb.legend(size_handles, ["10%", "50%", "90%"], title="Detection",
                 loc="lower center", bbox_to_anchor=(0.82, 1.005), ncol=3,
                 handletextpad=0.25, columnspacing=0.6, borderaxespad=0)
axb.add_artist(leg)
cbar = fig.colorbar(mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(0, vmax), cmap=EXPRESSION_CMAP),
                    ax=axb, fraction=0.012, pad=0.035)
cbar.set_label("Mean log-normalised expression", fontsize=6)
cbar.ax.tick_params(labelsize=5.5)
label_panel(axb, "b", "Expression of prespecified NP-state marker modules")

# c — stable candidate-gene connectivity, Prism-inspired bubble matrix
axc = fig.add_subplot(outer[2, 0])
edges = pd.read_csv(IN / "V1c_network_edges.csv")
sets = pd.read_csv(IN / "PREDECLARED_GENE_SETS.csv")
display = edges[edges.stability_across_seeds >= (2 / 3)].copy()
display["display_rule"] = "stability_across_seeds >= 2/3"
display.to_csv(SRC / "V1c_displayed_network_edges.csv", index=False)

set_members = {
    set_id: set(group.gene) for set_id, group in sets.groupby("set_id")
}
core_genes = list(sets.loc[sets.set_id == "CompressionCore20", "gene"])
partner_sets = {
    "Matrix": set_members["Matrix_remodelling"],
    "Core": set_members["CompressionCore20"],
    "Mechanosensor": set_members["Mechanosensor_YAP_ECM"],
}
degree_rows = []
for gene in core_genes:
    for partner_module, partner_genes in partner_sets.items():
        incident = display[
            ((display.gene_i == gene) & display.gene_j.isin(partner_genes)) |
            ((display.gene_j == gene) & display.gene_i.isin(partner_genes))
        ]
        degree_rows.append({
            "gene": gene,
            "partner_module": partner_module,
            "stable_edge_degree": len(incident),
            "mean_reciprocal_weight": (
                float(incident.reciprocal_mean_weight.mean()) if len(incident) else np.nan
            ),
            "mean_seed_stability": (
                float(incident.stability_across_seeds.mean()) if len(incident) else np.nan
            ),
            "display_rule": "top-1% edge with stability_across_seeds >= 2/3",
        })
degree = pd.DataFrame(degree_rows)
totals = degree.groupby("gene").stable_edge_degree.sum().sort_values(ascending=False)
gene_order_c = totals.index.tolist()
degree["gene_order"] = degree.gene.map({g: i for i, g in enumerate(gene_order_c)})
degree.to_csv(SRC / "V1c_core_gene_module_degree.csv", index=False)

partner_order = ["Matrix", "Core", "Mechanosensor"]
partner_color = {"Matrix": COL["matrix"], "Core": COL["core"],
                 "Mechanosensor": COL["mech"]}
partner_tint = {"Matrix": "#EAF6F1", "Core": "#F2EAF6",
                "Mechanosensor": "#FBF2E3"}
for xi, module in enumerate(partner_order):
    axc.axvspan(xi - 0.48, xi + 0.48, color=partner_tint[module], zorder=0)
    sub = degree[degree.partner_module == module].set_index("gene").reindex(gene_order_c)
    counts = sub.stable_edge_degree.fillna(0).to_numpy(float)
    y_c = np.arange(len(gene_order_c))
    nonzero = counts > 0
    axc.scatter(np.full(nonzero.sum(), xi), y_c[nonzero],
                s=16 + 11 * counts[nonzero], color=partner_color[module], alpha=0.90,
                edgecolor="white", linewidth=0.45, zorder=2)
    for yi, count in zip(y_c, counts):
        if count > 0:
            axc.text(xi, yi, f"{int(count)}", ha="center", va="center", fontsize=5.0,
                     color="white" if count >= 3 else "#2B2B2B", fontweight="bold", zorder=3)
        else:
            axc.text(xi, yi, "0", ha="center", va="center", fontsize=5.0,
                     color="#A8ADB2", zorder=3)
axc.set_xlim(-0.52, 2.52)
axc.set_ylim(len(gene_order_c) - 0.45, -0.55)
axc.set_xticks(range(3), ["Matrix-remodelling\nmodule", "Compression-responsive\ncandidate set", "Mechanosensor/\nYAP–ECM"])
axc.xaxis.tick_top()
axc.tick_params(axis="x", length=0, pad=2)
for tick, module in zip(axc.get_xticklabels(), partner_order):
    tick.set_color(partner_color[module]); tick.set_fontweight("bold")
axc.set_yticks(range(len(gene_order_c)), gene_order_c)
axc.tick_params(axis="y", length=0, labelsize=5.1)
for yi in np.arange(len(gene_order_c) - 1):
    axc.axhline(yi + 0.5, color="white", lw=0.7, zorder=1)
axc.text(0.00, -0.085,
         "Bubble area and label: stable top-1% edge degree (≥2/3 seeds); rows ordered by total degree",
         transform=axc.transAxes, fontsize=5.1, color="#555555", va="top")
for spine in axc.spines.values():
    spine.set_visible(False)
label_panel(axc, "c", "Stable candidate-gene connectivity across context modules")

# e — stability summaries
axe = fig.add_subplot(outer[2, 1])
stab = pd.read_csv(IN / "V1e_edge_stability.csv")
stab.to_csv(SRC / "V1e_edge_stability.csv", index=False)
label_map = {
    "GSE165722_seed_stability": "GSE165722 · seeds",
    "GSE165722_LODO_plus_cell_resampling": "GSE165722 · donor removal\n+ cell resampling",
    "GSE244889_seed_stability": "GSE244889 · seeds",
    "GSE244889_LODO_plus_cell_resampling": "GSE244889 · donor removal\n+ cell resampling",
    "GSE165722_vs_GSE244889_seed_aggregated": "Cross-dataset",
}
stab["label"] = stab.comparison.map(label_map)
y = np.arange(len(stab))[::-1]
colors = [COL["gse165722"] if r.dataset == "GSE165722" else
          COL["gse244889"] if r.dataset == "GSE244889" else "#333333"
          for r in stab.itertuples()]
markers = ["o" if r.resample_unit == "seed" else
           "s" if r.resample_unit == "LODO_plus_cell_resampling" else "D"
           for r in stab.itertuples()]
shade_rows(axe, y)
axe.axvspan(0.75, 0.80, color="#ECEFF1", zorder=0)
for yi, val, color, marker in zip(y, stab.stable_over_topk, colors, markers):
    axe.hlines(yi, 0.80, val, color=color, lw=1.45, alpha=0.80, zorder=2)
    axe.scatter(val, yi, color=color, marker=marker, s=33, edgecolor="white",
                lw=0.45, zorder=3)
    axe.text(min(val + 0.008, 0.994), yi, f"{val:.2f}", va="center", fontsize=5.7,
             color=color, fontweight="bold", ha="left")
axe.set_yticks(y, stab.label)
axe.set_xlim(0.75, 1.015); axe.set_xticks([0.80, 0.85, 0.90, 0.95, 1.00])
axe.set_ylim(-0.45, 4.55)
axe.set_xlabel("Fraction of stable top-1% edges")
axe.axvline(0.80, ls="--", color="#777777", lw=0.7)
axe.text(0.802, 4.30, "80% stability gate", ha="left", va="center",
         fontsize=5.3, color="#666666")
label_panel(axe, "e", "Edge stability across resampling and datasets")

# f — donor detectability on a linear scale
axf = fig.add_subplot(outer[3, :])
det = pd.read_csv(IN / "V1f_target_detectability.csv")
det = det[det.cell_group == "matrix_remodelling"].copy()
det.to_csv(SRC / "V1f_target_detectability_donor_values.csv", index=False)
genes = ["PIEZO1", "TRPV4", "YAP1", "WWTR1"]
summary = []
for gi, gene in enumerate(genes):
    for di, ds in enumerate(datasets):
        vals = det[(det.gene == gene) & (det.dataset == ds)].detection_fraction.to_numpy(float)
        x = gi + (-0.16 if di == 0 else 0.16)
        jitter = np.linspace(-0.045, 0.045, len(vals))
        color = COL["state"] if di == 0 else COL["other"]
        axf.scatter(np.full(len(vals), x) + jitter, vals, s=14, color=color, alpha=0.78,
                    edgecolor="white", lw=0.25, zorder=2)
        mean, lo, hi = donor_mean_t_ci(vals)
        axf.errorbar(x, mean, yerr=[[mean - lo], [hi - mean]], fmt="D", color=color,
                     markeredgecolor="white", markeredgewidth=0.4, ms=4, capsize=2.2, lw=1, zorder=3)
        summary.append({"dataset": ds, "gene": gene, "n_donors": len(vals), "mean": mean,
                        "donor_t95_low_clipped": lo, "donor_t95_high_clipped": hi,
                        "interval_note": "mean +/- t(0.975,n-1)*SE, clipped to [0,1]"})
pd.DataFrame(summary).to_csv(SRC / "V1f_target_detectability_summary.csv", index=False)
axf.axhline(0.01, color="#777777", ls="--", lw=0.75)
axf.text(3.47, 0.018, "1% detection gate", ha="right", va="bottom", fontsize=5.7, color="#666666")
axf.set_xlim(-0.55, 3.55); axf.set_ylim(-0.015, 1.02)
axf.set_xticks(range(4), genes); axf.set_ylabel("Detection fraction per donor")
axf.legend(handles=[Line2D([0], [0], marker="o", color="none", markerfacecolor=COL["state"],
                           markeredgecolor="white", label="GSE165722"),
                    Line2D([0], [0], marker="o", color="none", markerfacecolor=COL["other"],
                           markeredgecolor="white", label="GSE244889")],
           loc="upper left", ncol=2)
label_panel(axf, "f", "Donor-level target-gene detectability")

save_all(fig, "Supplementary_Figure_S2_network_context")
plt.close(fig)

print(json.dumps({"status": "OK", "figure": "S2", "output": str(OUT),
                  "source_files": sorted(p.name for p in SRC.glob("V1*.csv"))}, indent=2))
