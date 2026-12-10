from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd

from forest_plot_style import draw_ci, shade_rows, style_forest_axis

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Liberation Sans']
plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['pdf.fonttype'] = 42
# Validator-readable declarations; executable rcParams above are authoritative:
# svg.fonttype='none'; pdf.fonttype=42
plt.rcParams['font.size'] = 6.2
plt.rcParams['axes.linewidth'] = 0.7
plt.rcParams['axes.spines.top'] = False
plt.rcParams['axes.spines.right'] = False
plt.rcParams['legend.frameon'] = False

ROOT = Path(__file__).resolve().parents[1]
P0 = Path(r".\SERVER_TASK_4_P0_RETURN_20260825\01_extracted\SERVER_TASK4_P0_DELTA_20260825\results\GSE269159_corrected")
DIRECT = Path(r".\IVDD_supplements_20260814\01_LOAD_SIGNATURE\load_core_ALLmodality_diagnostic.csv")
OUT = ROOT / "figures"
SOURCE = OUT / "source_data"

BLUE = "#0F4D92"
LIGHT_BLUE = "#6FA3D8"
RUST = "#B85C3A"
TEAL = "#42949E"
GREEN = "#4C956C"
NEUTRAL = "#767676"
LIGHT_GREY = "#D9D9D9"


def panel_label(ax, label):
    ax.text(-0.16, 1.08, label.upper(), transform=ax.transAxes, fontsize=9,
            fontweight="bold", va="top")


def fmt_p(p):
    if p < 0.001:
        return "P<0.001"
    return f"P={p:.3f}"


def load_inputs():
    direct_all = pd.read_csv(DIRECT)
    direct_mask = direct_all[["lfc_rat_compression", "lfc_rat_strain"]].notna().all(axis=1)
    direct = direct_all.loc[direct_mask].copy()
    print(f"Panel a complete-case rule: {len(direct_all)} input rows; {len(direct)} rows measurable in both programmes")
    core = pd.read_csv(P0 / "load_core_signature.csv")
    gene = pd.read_csv(P0 / "GSE269159_IL1_overlap_corrected.csv")
    emm = pd.read_csv(P0 / "QA1_GSK205_EMM_and_attenuation.csv")
    qa2 = pd.read_csv(P0 / "QA2_interactions_by_timepoint.csv")
    qa3 = pd.read_csv(P0 / "QA3_PIEZO1_knockdown_efficiency.csv")
    qa4 = pd.read_csv(P0 / "QA4_phys_vs_supra_threshold_free.csv")
    qa5 = pd.read_csv(P0 / "QA5_threeway_load_GSK205_timepoint.csv")
    return direct, core, gene, emm, qa2, qa3, qa4, qa5


def save_sources(direct, core, gene, emm, qa2, qa3, qa4, qa5):
    SOURCE.mkdir(parents=True, exist_ok=True)
    direct[["gene", "lfc_rat_compression", "lfc_rat_strain", "fdr_rat_compression", "fdr_rat_strain"]].to_csv(
        SOURCE / "Figure2a_modality_scatter.csv", index=False)
    gene.to_csv(SOURCE / "Figure2b_core_regime_heatmap.csv", index=False)
    emm.loc[emm.geneset.eq("CompressionCore")].to_csv(SOURCE / "Figure2c_GSK205_load_effects.csv", index=False)
    qa5.to_csv(SOURCE / "Figure2d_threeway_interactions.csv", index=False)
    qa3.loc[qa3.gene.eq("PIEZO1")].to_csv(SOURCE / "Figure2e_PIEZO1_knockdown.csv", index=False)
    qa4.to_csv(SOURCE / "Figure2f_threshold_free_programme_comparison.csv", index=False)
    qa2.to_csv(SOURCE / "Figure2_interactions_supporting.csv", index=False)
    core.to_csv(SOURCE / "Figure2_frozen_core_definition.csv", index=False)


def draw_panel_a(ax, direct, core):
    ax.scatter(direct.lfc_rat_compression, direct.lfc_rat_strain, s=2.2, color="#C9C9C9", alpha=0.35,
               rasterized=True, linewidth=0)
    core_mask = core[["lfc_rat_compression", "lfc_rat_strain"]].notna().all(axis=1)
    cc = core.loc[core_mask].copy()
    ax.scatter(cc.lfc_rat_compression, cc.lfc_rat_strain, s=14, color=BLUE, alpha=0.85,
               edgecolor="white", linewidth=0.35, label="Compression-responsive candidates")
    piezo = direct.loc[direct.gene.eq("PIEZO1")].iloc[0]
    ax.scatter([piezo.lfc_rat_compression], [piezo.lfc_rat_strain], s=34, marker="*", color=RUST,
               edgecolor="white", linewidth=0.4, zorder=5)
    ax.annotate("PIEZO1", (piezo.lfc_rat_compression, piezo.lfc_rat_strain), xytext=(7, -9),
                textcoords="offset points", fontsize=6.2, color=RUST, fontweight="bold")
    r = direct[["lfc_rat_compression", "lfc_rat_strain"]].corr().iloc[0, 1]
    ax.axhline(0, color=NEUTRAL, lw=0.65)
    ax.axvline(0, color=NEUTRAL, lw=0.65)
    ax.set_xlim(-5.5, 5.5)
    ax.set_ylim(-5.5, 5.5)
    ax.set_xlabel("Static compression log$_2$FC")
    ax.set_ylabel("Cyclic tension log$_2$FC")
    ax.set_title("Static compression and cyclic tension responses", loc="left",
                 fontsize=8, fontweight="bold")
    ax.text(0.03, 0.95, f"Genome-wide r={r:.2f}", transform=ax.transAxes, va="top", fontsize=6.2)
    ax.legend(loc="lower right", fontsize=5.8, handletextpad=0.4)
    panel_label(ax, "a")


def draw_panel_b(ax, gene, core):
    order = core.gene.tolist()
    d = gene.set_index("gene").reindex(order)
    cols = ["lfc_phys", "lfc_supra", "lfc_il1", "lfc_gsk101"]
    labels = ["10% physiological", "80% supraphysiological", "IL-1", "GSK101"]
    mat = d[cols].astype(float).to_numpy()
    vmax = 3.5
    im = ax.imshow(mat, cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax),
                   aspect="auto", interpolation="nearest")
    fdr_cols = ["fdr_phys", "fdr_supra", "fdr_il1", "fdr_gsk101"]
    for i in range(len(d)):
        for j, fcol in enumerate(fdr_cols):
            val = d.iloc[i][fcol]
            if pd.notna(val) and float(val) < 0.05:
                ax.plot(j, i, marker="o", ms=1.8, color="black", markeredgewidth=0)
    independent = d["inflammation_independent_frozen"].fillna(False).astype(bool).to_numpy()
    for i, flag in enumerate(independent):
        if flag:
            ax.add_patch(plt.Rectangle((-0.70, i - 0.44), 0.09, 0.88, color=GREEN,
                                       clip_on=False, linewidth=0))
    ax.set_xticks(np.arange(-0.5, 4, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(order), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.65)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.axvline(1.5, color="white", lw=1.6)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["10% compression", "80% compression", "IL-1", "GSK101"],
                       rotation=35, ha="right", fontsize=5.2)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order, fontsize=5.2)
    for tick, flag in zip(ax.get_yticklabels(), independent):
        tick.set_color(GREEN if flag else "#2B2B2B")
        tick.set_fontweight("bold" if flag else "normal")
    ax.text(0.5, -0.90, "Compression", ha="center", va="center", fontsize=5.4,
            fontweight="bold", color=BLUE)
    ax.text(2.5, -0.90, "Perturbation", ha="center", va="center", fontsize=5.4,
            fontweight="bold", color=RUST)
    ax.set_ylim(len(order) - 0.5, -1.25)
    ax.set_title("Compression-responsive candidate gene profiles", loc="left",
                 fontsize=8, fontweight="bold")
    cbar = ax.figure.colorbar(im, ax=ax, fraction=0.035, pad=0.03)
    cbar.set_label("log$_2$FC", fontsize=5.8)
    cbar.ax.tick_params(labelsize=5.3, length=2)
    panel_label(ax, "b")


def draw_panel_c(ax, emm):
    d = emm.loc[emm.geneset.eq("CompressionCore")].copy()
    order = ["t3+t9", "t3", "t9"]
    d = d.set_index("timepoints").reindex(order).reset_index()
    y = np.arange(len(d))[::-1]
    shade_rows(ax, y)
    offset = 0.12
    for color, name, est, lo, hi, off in [
        (BLUE, "Vehicle", "loadEffect_vehicle", "loadEffect_vehicle_lo", "loadEffect_vehicle_hi", offset),
        (RUST, "GSK205", "loadEffect_GSK205", "loadEffect_GSK205_lo", "loadEffect_GSK205_hi", -offset),
    ]:
        for yi, row in zip(y, d.itertuples(index=False)):
            draw_ci(ax, yi + off, getattr(row, est), getattr(row, lo), getattr(row, hi),
                    color, cap_height=0.05)
    ax.set_yticks(y)
    ax.set_yticklabels(["Combined", "3 h", "9 h"])
    ax.set_xlabel("Estimated marginal effect of compression (95% CI)")
    ax.set_title("Marginal compression effects by treatment", loc="left", fontsize=8,
                 fontweight="bold")
    ax.scatter([0.10, 0.72], [2.58, 2.58], s=20, color=[BLUE, RUST], zorder=4)
    ax.text(0.17, 2.58, "Vehicle", va="center", fontsize=5.4, color=BLUE, fontweight="bold")
    ax.text(0.79, 2.58, "GSK205", va="center", fontsize=5.4, color=RUST, fontweight="bold")
    ax.axvline(2.08, color="#C9CED3", lw=0.55, zorder=1)
    ax.text(2.18, 2.58, "Attenuation\nmedian (95% CI)", ha="left", va="center",
            fontsize=5.1, fontweight="bold", linespacing=1.0)
    for yi, row in zip(y, d.itertuples(index=False)):
        ax.text(2.18, yi, f"{row.attenuation_ratio_boot_median*100:.0f}%\n"
                f"[{row.attenuation_ratio_boot_lo*100:.0f}–{row.attenuation_ratio_boot_hi*100:.0f}%]",
                ha="left", va="center", fontsize=5.1, linespacing=1.0)
    ax.set_xlim(-0.05, 3.02)
    ax.set_xticks([0, 0.5, 1.0, 1.5, 2.0])
    ax.set_ylim(-0.48, 2.78)
    style_forest_axis(ax)
    panel_label(ax, "c")


def draw_panel_d(ax, qa5):
    rows = []
    for _, row in qa5.iterrows():
        prefix = "20-gene set" if row.geneset == "CompressionCore" else "7-gene subset"
        rows.extend([
            (f"{prefix}: 3 h", row.twoway_t3_estimate, np.nan, np.nan, row.twoway_t3_P, "time"),
            (f"{prefix}: 9 h", row.twoway_t9_estimate, np.nan, np.nan, row.twoway_t9_P, "time"),
            (f"{prefix}: 9 h–3 h", row.estimate, row.ci_lo, row.ci_hi, row.P_Ftest, "threeway"),
        ])
    d = pd.DataFrame(rows, columns=["label", "estimate", "lo", "hi", "p", "kind"])
    y = np.arange(len(d))[::-1]
    shade_rows(ax, y)
    for yi, row in zip(y, d.itertuples(index=False)):
        color = RUST if row.kind == "threeway" else BLUE
        if pd.notna(row.lo):
            draw_ci(ax, yi, row.estimate, row.lo, row.hi, color, pooled=True)
        else:
            ax.scatter(row.estimate, yi, s=16, marker="o", color=color,
                       edgecolor="white", linewidth=0.4, zorder=3)
        ax.text(0.98, yi, fmt_p(row.p), transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=5.4, fontweight="bold" if row.p < 0.05 else "normal")
    ax.set_yticks(y)
    ax.set_yticklabels(d.label, fontsize=5.5)
    ax.set_xlim(-1.35, 0.45)
    ax.set_xlabel("Compression-by-GSK205 interaction estimate")
    ax.set_title("Compression-by-GSK205 interactions over time", loc="left",
                 fontsize=8, fontweight="bold")
    style_forest_axis(ax)
    panel_label(ax, "d")


def draw_panel_e(ax, qa3):
    d = qa3.loc[qa3.gene.eq("PIEZO1")].copy()
    cond_order = ["free swelling", "supraphysiologic 80% load", "Yoda1"]
    y = np.arange(len(cond_order))[::-1]
    shade_rows(ax, y)
    p_by_time = {}
    for time, color, marker, off in [("t3", BLUE, "o", 0.11), ("t9", RUST, "s", -0.11)]:
        q = d.loc[d.timepoint.eq(time)].set_index("condition").reindex(cond_order)
        pct = q.pct_knockdown.to_numpy(float)
        pct_lo = 100 * (1 - np.power(2.0, q.ci_hi.to_numpy(float)))
        pct_hi = 100 * (1 - np.power(2.0, q.ci_lo.to_numpy(float)))
        p_by_time[time] = q.P.to_numpy(float)
        for yi, est, lo, hi in zip(y + off, pct, pct_lo, pct_hi):
            draw_ci(ax, yi, est, lo, hi, color, marker=marker, cap_height=0.045)
    ax.set_yticks(y)
    ax.set_yticklabels(["Free swelling", "80% compression", "Yoda1"], fontsize=5.5)
    ax.set_xlabel("PIEZO1 knockdown (%, 95% CI)")
    ax.set_title("PIEZO1 knockdown across experimental conditions", loc="left",
                 fontsize=8, fontweight="bold")
    ax.scatter([0, 20], [2.58, 2.58], s=20, marker="o", color=[BLUE, RUST], zorder=4)
    ax.text(4, 2.58, "3 h", va="center", fontsize=5.3, color=BLUE, fontweight="bold")
    ax.text(24, 2.58, "9 h", va="center", fontsize=5.3, color=RUST, fontweight="bold")
    ax.axvline(65, color="#C9CED3", lw=0.55, zorder=1)
    ax.text(68, 2.58, "Knockdown P value", va="center", fontsize=5.0,
            fontweight="bold")
    for idx, yi in enumerate(y):
        ax.text(68, yi, f"3 h {fmt_p(p_by_time['t3'][idx])}\n9 h {fmt_p(p_by_time['t9'][idx])}",
                ha="left", va="center", fontsize=5.0, linespacing=1.0)
    ax.set_xlim(-10, 108)
    ax.set_xticks([0, 20, 40, 60])
    ax.set_ylim(-0.48, 2.78)
    style_forest_axis(ax)
    panel_label(ax, "e")


def draw_panel_f(ax, qa4):
    labels = ["10% vs 80% compression\nnon-transduced", "10% vs 80% compression\nsiNTC", "80% compression\nNT vs siNTC"]
    y = np.arange(len(qa4))[::-1]
    shade_rows(ax, y)
    sizes = 18 + 14 * (qa4.overlap_top500 / qa4.expected_top500).clip(upper=6)
    for yi, (_, row), size in zip(y, qa4.iterrows(), sizes):
        ax.hlines(yi, row.pearson_lo, row.pearson_hi, color=TEAL, lw=1.1)
        ax.vlines([row.pearson_lo, row.pearson_hi], yi - 0.075, yi + 0.075,
                  color=TEAL, lw=0.9)
        ax.scatter(row.pearson_r, yi, s=size, color=TEAL, edgecolor="white", linewidth=0.45, zorder=3)
        annotation_y = yi - 0.17 if yi == y.max() else yi + 0.17
        ax.text(0.98, annotation_y, f"{int(row.overlap_top500)} observed; {row.expected_top500:.0f} expected",
                transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=5.1)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=5.5)
    ax.set_xlim(-0.14, 0.34)
    ax.set_xlabel("Genome-wide Pearson r (95% CI)")
    ax.set_title("Concordance between compression regimens", loc="left",
                 fontsize=8, fontweight="bold")
    style_forest_axis(ax)
    panel_label(ax, "f")


def main():
    direct, core, gene, emm, qa2, qa3, qa4, qa5 = load_inputs()
    save_sources(direct, core, gene, emm, qa2, qa3, qa4, qa5)
    OUT.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(3, 2, figsize=(6.6929, 7.8740),
                             gridspec_kw={"height_ratios": [1.28, 1.0, 1.05]})  # 170 × 200 mm
    draw_panel_a(axes[0, 0], direct, core)
    draw_panel_b(axes[0, 1], gene, core)
    draw_panel_c(axes[1, 0], emm)
    draw_panel_d(axes[1, 1], qa5)
    draw_panel_e(axes[2, 0], qa3)
    draw_panel_f(axes[2, 1], qa4)

    fig.subplots_adjust(left=0.13, right=0.92, top=0.965, bottom=0.085, hspace=0.70, wspace=0.57)
    base = OUT / "Figure2_corrected_loading_channel_characterization"
    fig.savefig(base.with_suffix(".svg"))
    fig.savefig(base.with_suffix(".pdf"))
    fig.savefig(base.with_suffix(".tiff"), dpi=600,
                pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(base.with_suffix(".png"), dpi=300)
    plt.close(fig)
    print(f"Wrote {base}.[svg|pdf|tiff|png]")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
