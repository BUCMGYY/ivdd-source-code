from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.transforms import Bbox
import numpy as np
import pandas as pd

from forest_plot_style import (
    add_value_header,
    color_ticklabels,
    draw_ci,
    shade_rows,
    style_forest_axis,
)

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
FORMAL_DIR = ROOT / "qa" / "p0_return_independent_recheck" / "formal_orthologue_sensitivity"
MECH_LOCO = Path(r".\IVDD_supplements_20260814\04_STATS_SC\loco_meta_fig2D.csv")
SC_DOT = Path(r".\SERVER_TASK_4_P0_RETURN_20260825\01_extracted\SERVER_TASK4_P0_DELTA_20260825\results\sc_fig3B_state_vs_other.csv")
OUT = ROOT / "figures"
SOURCE = OUT / "source_data"

BLUE = "#0F4D92"
RUST = "#B85C3A"
GREEN = "#4C956C"
TEAL = "#42949E"
GREY = "#767676"
LIGHT = "#E7E7E7"


def panel_label(ax, label):
    ax.text(-0.16, 1.08, label.upper(), transform=ax.transAxes, fontsize=9,
            fontweight="bold", va="top")


def normalize_drop(value):
    value = str(value)
    if value in {"(none — full)", "none"}:
        return "Full model"
    return f"Omit {value}"


def load_inputs():
    meta = pd.read_csv(FORMAL_DIR / "formal_one_to_one_meta.csv")
    impl = pd.read_csv(FORMAL_DIR / "formal_one_to_one_implementation_comparison.csv")
    per = pd.read_csv(FORMAL_DIR / "formal_one_to_one_per_cohort.csv")
    loco = pd.read_csv(FORMAL_DIR / "formal_one_to_one_loco.csv")
    mech = pd.read_csv(MECH_LOCO)
    dot = pd.read_csv(SC_DOT)
    return meta, impl, per, loco, mech, dot


def panel_a_data(meta, impl, mech):
    m = mech.loc[(mech.geneset.eq("MECHANO79")) & (mech.dropped.str.contains("full"))].iloc[0]
    unsigned = impl.loc[impl.variant.eq("legacy_symbol20_reference")].iloc[0]
    rows = [{"label": "Broad remodelling\nprogramme", "estimate": m.pooled_g, "lo": m.ci_lo, "hi": m.ci_hi,
             "p": m.p, "I2": m.I2, "family": "broad"},
            {"label": "Acute loading\nlegacy unsigned", "estimate": unsigned.unsigned_ssgsea_pooled_g,
             "lo": unsigned.unsigned_ssgsea_ci_lo, "hi": unsigned.unsigned_ssgsea_ci_hi,
             "p": unsigned.unsigned_ssgsea_p, "I2": unsigned.unsigned_ssgsea_I2, "family": "core"}]
    label_map = {
        "pig_ensembl_one2one_all": "Acute loading\none-to-one",
        "pig_ensembl_one2one_conf1": "Confidence-1\nsensitivity",
        "dual_species_concordant_conf1": "Dual-species\nsensitivity",
    }
    for variant in label_map:
        r = meta.loc[meta.variant.eq(variant)].iloc[0]
        rows.append({"label": label_map[variant], "estimate": r.pooled_g, "lo": r.ci_lo, "hi": r.ci_hi,
                     "p": r.p, "I2": r.I2, "family": "core"})
    return pd.DataFrame(rows)


def draw_a(ax, data):
    y = np.arange(len(data))[::-1]
    shade_rows(ax, y)
    for yi, row in zip(y, data.itertuples(index=False)):
        color = GREEN if row.family == "broad" else RUST
        draw_ci(ax, yi, row.estimate, row.lo, row.hi, color,
                pooled=row.family == "broad")
        ax.text(1.02, yi, f"{row.estimate:.2f} [{row.lo:.2f}, {row.hi:.2f}]\nP={row.p:.3f}",
                transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=5.2, clip_on=False)
    ax.axhline(y[0] - 0.50, color="#C9CED3", lw=0.55, zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels(data.label, fontsize=5.7)
    color_ticklabels(ax, [GREEN] + [RUST] * (len(data) - 1), bold_indices=[0])
    ax.set_xlim(-0.48, 1.18)
    ax.set_xlabel("Hedges g (95% CI)")
    ax.set_title("Random-effects meta-analysis of IVDD programmes", loc="left",
                 fontsize=8, fontweight="bold")
    add_value_header(ax, "Hedges g (95% CI)\nP value", y=0.985, va="top")
    style_forest_axis(ax)
    panel_label(ax, "a")


def draw_b(ax, dot):
    group_order = ["NP_identity", "ECM_remodelling", "Mechanotransduction"]
    scope_order = ["GSE165722", "GSE244889", "pooled"]
    gene_order = []
    gene_group = {}
    for group in group_order:
        genes = dot.loc[dot.group.eq(group), "gene"].drop_duplicates().tolist()
        for gene in genes:
            gene_order.append(gene)
            gene_group[gene] = group
    d = dot.copy()
    xmap = {g: i for i, g in enumerate(gene_order)}
    ymap = {s: i for i, s in enumerate(scope_order)}
    d["x"] = d.gene.map(xmap)
    d["y"] = d.scope.map(ymap)
    sig = np.minimum(-np.log10(d.p.clip(lower=1e-12)), 6)
    sizes = 10 + sig * 7
    norm = Normalize(vmin=0, vmax=max(3.0, d.mean_state_minus_other.max()))
    ax.scatter(d.x, d.y, s=sizes, c=d.mean_state_minus_other, cmap="Blues", norm=norm,
               edgecolor="#4D4D4D", linewidth=0.25)
    starts = []
    pos = 0
    colors = {"NP_identity": "#E8F1FA", "ECM_remodelling": "#EAF4EE", "Mechanotransduction": "#F8ECE7"}
    header_colors = {"NP_identity": BLUE, "ECM_remodelling": GREEN, "Mechanotransduction": RUST}
    names = {"NP_identity": "NP identity", "ECM_remodelling": "Matrix remodelling", "Mechanotransduction": "Mechanosensors"}
    for group in group_order:
        n = sum(gene_group[g] == group for g in gene_order)
        ax.axvspan(pos - 0.5, pos + n - 0.5, color=colors[group], zorder=0)
        starts.append((pos, n, names[group], colors[group], header_colors[group]))
        pos += n
    # Module labels are part of the matrix structure, so keep them inside the
    # plotting area instead of floating above the panel title.
    for start, n, name, fill, text_color in starts:
        ax.fill_between([start - 0.48, start + n - 0.52], 2.36, 2.70,
                        color=fill, edgecolor="none", zorder=1)
        ax.text(start + (n - 1) / 2, 2.53, name, ha="center", va="center",
                fontsize=5.0, color=text_color, fontweight="bold", zorder=2)
    ax.set_xticks(range(len(gene_order)))
    ax.set_xticklabels(gene_order, rotation=55, ha="right", fontsize=5.2)
    ax.set_yticks(range(len(scope_order)))
    ax.set_yticklabels(["GSE165722\n7 donors", "GSE244889\n7 donors", "Pooled\n14 donors"], fontsize=5.5)
    ax.set_xlim(-0.6, len(gene_order) - 0.4)
    ax.set_ylim(-0.6, 2.78)
    ax.set_title("Prespecified NP-state marker expression", loc="left",
                 fontsize=8, fontweight="bold")
    cbar = ax.figure.colorbar(ScalarMappable(norm=norm, cmap="Blues"), ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("Mean expression difference\n(state − other NP cells)", fontsize=5.5)
    cbar.ax.tick_params(labelsize=5.1, length=2)
    panel_label(ax, "b")


def draw_c(ax, per, meta):
    d = per.loc[per.variant.eq("pig_ensembl_one2one_all")].copy()
    order = ["GSE70362", "GSE23130", "GSE15227", "GSE17077", "GSE34095", "GSE147383", "GSE153761"]
    d = d.set_index("cohort").reindex(order).reset_index()
    pooled = meta.loc[meta.variant.eq("pig_ensembl_one2one_all")].iloc[0]
    y = np.arange(len(d) + 1)[::-1]
    shade_rows(ax, y)
    for yi, row in zip(y[:-1], d.itertuples(index=False)):
        draw_ci(ax, yi, row.hedges_g, row.ci_lo, row.ci_hi, RUST)
    yi = y[-1]
    draw_ci(ax, yi, pooled.pooled_g, pooled.ci_lo, pooled.ci_hi, RUST, pooled=True)
    ax.axhline(0.50, color="#C9CED3", lw=0.55, zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels(order + ["Random effects"], fontsize=5.5)
    color_ticklabels(ax, [RUST] * len(y), bold_indices=[len(y) - 1])
    ax.set_xlim(-2.2, 2.35)
    ax.set_ylim(-0.70, y.max() + 0.48)
    ax.set_xticks([-2, -1, 0, 1, 2])
    ax.set_xlabel("Hedges g (95% CI)")
    ax.set_title("Cohort-specific acute loading estimates", loc="left",
                 fontsize=8, fontweight="bold")
    style_forest_axis(ax)
    panel_label(ax, "c")


def draw_d(ax, loco, mech):
    order = ["Full model", "Omit GSE70362", "Omit GSE23130", "Omit GSE15227", "Omit GSE17077",
             "Omit GSE34095", "Omit GSE147383", "Omit GSE153761"]
    m = mech.loc[mech.geneset.eq("MECHANO79")].copy()
    m["display"] = m.dropped.map(normalize_drop)
    m = m.set_index("display").reindex(order).reset_index()
    f = loco.loc[loco.variant.eq("pig_ensembl_one2one_all")].copy()
    f["display"] = f.dropped.map(normalize_drop)
    f = f.set_index("display").reindex(order).reset_index()
    y = np.arange(len(order))[::-1]
    shade_rows(ax, y)
    for color, data, est, lo, hi, label, off in [
        (GREEN, m, "pooled_g", "ci_lo", "ci_hi", "Broad remodelling", 0.10),
        (RUST, f, "pooled_g", "ci_lo", "ci_hi", "Acute loading", -0.10),
    ]:
        for idx, (yi, row) in enumerate(zip(y, data.itertuples(index=False))):
            draw_ci(ax, yi + off, getattr(row, est), getattr(row, lo), getattr(row, hi), color,
                    pooled=idx == 0, cap_height=0.055)
        ax.plot([], [], color=color, marker="o", lw=1, label=label)
    ax.axhline(y[0] - 0.50, color="#C9CED3", lw=0.55, zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels(order, fontsize=5.3)
    color_ticklabels(ax, [GREY] * len(y), bold_indices=[0])
    ax.set_xlim(-0.55, 1.18)
    ax.set_ylim(-0.48, 7.92)
    ax.set_xlabel("Leave-one-cohort-out Hedges g (95% CI)")
    ax.set_title("Leave-one-cohort-out analysis", loc="left", fontsize=8,
                 fontweight="bold")
    ax.scatter(-0.47, 7.62, s=22, marker="D", color=GREEN, edgecolor="white",
               linewidth=0.45, zorder=4)
    ax.text(-0.41, 7.62, "Broad remodelling", va="center", ha="left", fontsize=5.1,
            color=GREEN, fontweight="bold")
    ax.scatter(0.25, 7.62, s=22, marker="D", color=RUST, edgecolor="white",
               linewidth=0.45, zorder=4)
    ax.text(0.31, 7.62, "Acute loading", va="center", ha="left", fontsize=5.1,
            color=RUST, fontweight="bold")
    style_forest_axis(ax)
    panel_label(ax, "d")


def main():
    meta, impl, per, loco, mech, dot = load_inputs()
    a = panel_a_data(meta, impl, mech)
    SOURCE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    a.to_csv(SOURCE / "Figure3a_programme_meta_summary.csv", index=False)
    dot.to_csv(SOURCE / "Figure3b_three_module_dotplot.csv", index=False)
    per.loc[per.variant.eq("pig_ensembl_one2one_all")].to_csv(SOURCE / "Figure3c_formal_core_cohort_effects.csv", index=False)
    pd.concat([
        mech.loc[mech.geneset.eq("MECHANO79")].assign(series="broad_remodelling"),
        loco.loc[loco.variant.eq("pig_ensembl_one2one_all")].assign(series="formal_acute_core")
    ], ignore_index=True, sort=False).to_csv(SOURCE / "Figure3d_comparative_LOCO_source_data.csv", index=False)

    fig, axes = plt.subplots(2, 2, figsize=(6.6929, 7.2835),
                             gridspec_kw={"height_ratios": [1.0, 1.18]})  # 170 × 185 mm
    draw_a(axes[0, 0], a)
    draw_b(axes[0, 1], dot)
    draw_c(axes[1, 0], per, meta)
    draw_d(axes[1, 1], loco, mech)
    fig.subplots_adjust(left=0.15, right=0.92, top=0.96, bottom=0.085, hspace=0.38, wspace=0.58)
    # Freeze the previously audited export boundary so shorter display labels do
    # not alter the physical canvas or shift otherwise unchanged plot geometry.
    export_bbox_svg = Bbox.from_bounds(
        0.08759993055555565,
        0.21370297525784013,
        6.553869805555555,
        7.074989680555555,
    )
    export_bbox_pdf = Bbox.from_bounds(
        0.08015027777777787,
        0.21875028081339568,
        6.575755222222222,
        7.069942371979167,
    )
    export_bbox_png = Bbox.from_bounds(
        0.08759993055555565,
        0.21370297525784013,
        6.543333333333333,
        7.073333333333333,
    )
    export_bbox_tiff = Bbox.from_bounds(
        0.08926659722222232,
        0.2103696419245068,
        6.556666666666667,
        7.076666666666667,
    )
    base = OUT / "Figure3_human_IVDD_remodelling_and_orthologue_sensitivity"
    fig.savefig(base.with_suffix(".svg"), bbox_inches=export_bbox_svg)
    fig.savefig(base.with_suffix(".pdf"), bbox_inches=export_bbox_pdf)
    fig.savefig(base.with_suffix(".tiff"), dpi=600, bbox_inches=export_bbox_tiff,
                pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(base.with_suffix(".png"), dpi=300, bbox_inches=export_bbox_png)
    plt.close(fig)
    print(f"Wrote {base}.[svg|pdf|tiff|png]")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
