from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
# Validator-readable declarations; the executable rcParams above are authoritative:
# svg.fonttype='none'; pdf.fonttype=42
plt.rcParams['font.size'] = 7
plt.rcParams['axes.linewidth'] = 0.7
plt.rcParams['axes.spines.top'] = False
plt.rcParams['axes.spines.right'] = False
plt.rcParams['legend.frameon'] = False

ROOT = Path(__file__).resolve().parents[1]
MECHANO = Path(r".\IVDD_supplements_20260814\04_STATS_SC\loco_meta_fig2D.csv")
FORMAL = ROOT / "qa" / "p0_return_independent_recheck" / "formal_orthologue_sensitivity" / "formal_one_to_one_loco.csv"
OUT = ROOT / "figures"
SOURCE = OUT / "source_data"

BLUE = "#0F4D92"
RUST = "#B85C3A"
NEUTRAL = "#767676"


def normalize_drop(value):
    value = str(value)
    if value in {"(none — full)", "none"}:
        return "Full model"
    return f"Omit {value}"


def load_data():
    mech = pd.read_csv(MECHANO)
    mech = mech.loc[mech["geneset"].eq("MECHANO79")].copy()
    mech = mech.rename(columns={"pooled_g": "estimate", "ci_lo": "ci_low", "ci_hi": "ci_high"})
    mech["analysis"] = "MECHANO79"
    mech["display_label"] = mech["dropped"].map(normalize_drop)

    formal = pd.read_csv(FORMAL)
    formal = formal.loc[formal["variant"].eq("pig_ensembl_one2one_all")].copy()
    formal = formal.rename(columns={"pooled_g": "estimate", "ci_lo": "ci_low", "ci_hi": "ci_high"})
    formal["analysis"] = "CompressionCore20\nformal one-to-one"
    formal["display_label"] = formal["dropped"].map(normalize_drop)

    order = [
        "Full model", "Omit GSE70362", "Omit GSE23130", "Omit GSE15227",
        "Omit GSE17077", "Omit GSE34095", "Omit GSE147383", "Omit GSE153761",
    ]
    keep = ["analysis", "display_label", "estimate", "ci_low", "ci_high", "p", "I2", "k"]
    mech = mech[keep].set_index("display_label").reindex(order).reset_index()
    formal = formal[keep].set_index("display_label").reindex(order).reset_index()
    combined = pd.concat([mech, formal], ignore_index=True)
    if combined[["estimate", "ci_low", "ci_high"]].isna().any().any():
        raise ValueError("Missing an expected full or leave-one-cohort-out estimate")
    return mech, formal, combined


def forest(ax, df, color, title, panel):
    y = list(range(len(df)))[::-1]
    shade_rows(ax, y)
    for idx, (yi, row) in enumerate(zip(y, df.itertuples(index=False))):
        is_full = idx == 0
        draw_ci(ax, yi, row.estimate, row.ci_low, row.ci_high, color, pooled=is_full)
        ax.text(1.11, yi, f"{row.estimate:.2f} [{row.ci_low:.2f}, {row.ci_high:.2f}]",
                transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=6.3,
                fontweight="bold" if is_full else "normal", clip_on=False)
    ax.axhline(y[0] - 0.50, color="#C9CED3", lw=0.55, zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels(df["display_label"])
    color_ticklabels(ax, [color] * len(y), bold_indices=[0])
    # Reserve a shallow in-panel header strip above the first estimate.  The
    # model statistic and numeric-column heading sit here, while the panel
    # title remains on a separate line above the axes.
    ax.set_ylim(-0.75, len(df) - 0.05)
    ax.set_xlim(-0.52, 1.12)
    ax.set_xticks([-0.5, 0, 0.5, 1.0])
    ax.set_xlabel("Hedges g (95% CI)")
    ax.set_title(title, loc="left", fontsize=8, fontweight="bold", y=1.085, pad=0)
    ax.text(-0.15, 1.145, panel.upper(), transform=ax.transAxes, fontsize=9,
            fontweight="bold", va="top")
    add_value_header(ax, "Hedges g (95% CI)", x=1.11, y=1.008,
                     va="bottom", fontsize=5.5)
    style_forest_axis(ax)


def main():
    mech, formal, combined = load_data()
    SOURCE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    combined.to_csv(SOURCE / "Figure3d_LOCO_source_data.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(6.6929, 3.9370), sharex=True)  # 170 × 100 mm
    forest(axes[0], mech, BLUE, "Broad matrix-remodelling programme", "a")
    forest(axes[1], formal, RUST, "Orthologue-mapped acute core", "b")
    axes[1].set_yticklabels([])
    axes[1].tick_params(axis="y", length=0)

    m = mech.iloc[0]
    f = formal.iloc[0]
    axes[0].text(0.00, 1.008, f"Full model: P={m.p:.3f}; I²={m.I2:.0f}%", transform=axes[0].transAxes,
                 fontsize=6.3, color=BLUE, va="bottom")
    axes[1].text(0.00, 1.008, f"Full model: P={f.p:.3f}; I²={f.I2:.0f}%", transform=axes[1].transAxes,
                 fontsize=6.3, color=RUST, va="bottom")
    fig.subplots_adjust(left=0.17, right=0.89, top=0.80, bottom=0.15, wspace=0.56)

    base = OUT / "Figure3d_formal_orthologue_LOCO"
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".tiff"), dpi=600, bbox_inches="tight",
                pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {base}.[svg|pdf|tiff|png]")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
