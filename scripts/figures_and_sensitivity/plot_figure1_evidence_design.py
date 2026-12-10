from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
import pandas as pd

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Liberation Sans']
plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['pdf.fonttype'] = 42
# Validator-readable declarations; executable rcParams above are authoritative:
# svg.fonttype='none'; pdf.fonttype=42
plt.rcParams['font.size'] = 6.4

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
SOURCE = OUT / "source_data"

NAVY = "#0F4D92"
BLUE_FILL = "#E8F1FA"
TEAL = "#42949E"
TEAL_FILL = "#E5F2F3"
RUST = "#B85C3A"
RUST_FILL = "#F8ECE7"
GREEN = "#4C956C"
GREEN_FILL = "#EAF4EE"
GREY = "#767676"
LIGHT = "#F5F5F5"
DARK = "#272727"


ELEMENTS = [
    ("layer1", "Applied mechanical loading", "Experimental provenance", "rat NP static compression; porcine 10% cyclic compression; cyclic tension analysed separately", "PASS"),
    ("layer2", "Acute compression-response programme", "Within-dataset characterization", "CompressionCore20; GSK205 partial attenuation; siPIEZO1 perturbation assessment", "PASS_WITH_LIMITS"),
    ("layer3", "Human IVDD cohorts", "Cohort- and donor-level association", "7 bulk cohorts (125 samples); 2 single-cell datasets (15 donors)", "PASS_WITH_HETEROGENEITY"),
    ("layer4", "Computational analyses", "Contextual evidence", "scPRINT network context; perturbation benchmark; structural analyses", "SUPPLEMENTARY"),
    ("boundary1", "Supported inferences", "Scope of inference", "modality-specific response; partial attenuation; chronic remodelling association", "ACTIVE"),
    ("boundary2", "Unsupported inferences", "Scope of inference", "single-channel necessity; diagnosis; virtual-cell validation; efficacy or gating", "PROHIBITED"),
]


def box(ax, x, y, w, h, fc, ec, title, subtitle, lines, number):
    patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.018",
                           facecolor=fc, edgecolor=ec, linewidth=1.1)
    ax.add_patch(patch)
    ax.add_patch(Circle((x + 0.055 * w, y + h - 0.12 * h), 0.035, facecolor=ec, edgecolor="none"))
    ax.text(x + 0.055 * w, y + h - 0.12 * h, str(number), color="white", ha="center", va="center",
            fontsize=7.0, fontweight="bold")
    ax.text(x + 0.25 * w, y + h - 0.08 * h, title, ha="left", va="top", fontsize=7.2,
            fontweight="bold", color=DARK, linespacing=1.0)
    ax.text(x + 0.06 * w, y + h - 0.29 * h, subtitle, ha="left", va="top", fontsize=6.2,
            color=ec, fontweight="bold")
    yy = y + h - 0.43 * h
    for line in lines:
        ax.text(x + 0.07 * w, yy, "• " + line, ha="left", va="top", fontsize=6.0, color=DARK)
        yy -= 0.105 * h


def arrow(ax, x1, x2, y):
    ax.add_patch(FancyArrowPatch((x1, y), (x2, y), arrowstyle="-|>", mutation_scale=11,
                                 linewidth=1.2, color=GREY, shrinkA=3, shrinkB=3))


def main():
    SOURCE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(ELEMENTS, columns=["element_id", "title", "evidence_role", "content", "status"]).to_csv(
        SOURCE / "Figure1_evidence_design_elements.csv", index=False)

    fig, ax = plt.subplots(figsize=(6.6929, 4.1339))  # 170 × 105 mm
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    xs = [0.02, 0.265, 0.51, 0.755]
    w, y, h = 0.215, 0.40, 0.55
    box(ax, xs[0], y, w, h, BLUE_FILL, NAVY, "Applied mechanical\nloading", "Experimental loading paradigms",
        ["Rat NP static compression", "Porcine 10% cyclic compression", "Tension analysed separately", "No ≥3-of-4 dataset consensus"], 1)
    box(ax, xs[1], y, w, h, TEAL_FILL, TEAL, "Acute compression\nresponse", "Within-dataset characterization",
        ["Prespecified CompressionCore20", "GSK205 attenuation: 39%", "Residual compression response", "Limited siPIEZO1 knockdown"], 2)
    box(ax, xs[2], y, w, h, GREEN_FILL, GREEN, "Human IVDD\ncohorts", "Cohort- and donor-level analyses",
        ["7 bulk cohorts; 125 samples", "Broad matrix-remodelling signal", "2 single-cell datasets; 15 donors", "Between-donor heterogeneity"], 3)
    box(ax, xs[3], y, w, h, RUST_FILL, RUST, "Computational\nanalyses", "Contextual evidence",
        ["scPRINT network context", "Perturbation-model concordance", "Target-specific redocking validation", "Exploratory structural evidence"], 4)

    for i in range(3):
        arrow(ax, xs[i] + w, xs[i + 1], y + 0.235)

    ax.text(0.02, 0.285, "Scope of inference", fontsize=7.4, fontweight="bold", color=DARK, ha="left")
    allowed = FancyBboxPatch((0.02, 0.075), 0.45, 0.16, boxstyle="round,pad=0.012,rounding_size=0.015",
                             facecolor=GREEN_FILL, edgecolor=GREEN, linewidth=1.0)
    prohibited = FancyBboxPatch((0.53, 0.075), 0.45, 0.16, boxstyle="round,pad=0.012,rounding_size=0.015",
                                facecolor=LIGHT, edgecolor=GREY, linewidth=1.0)
    ax.add_patch(allowed)
    ax.add_patch(prohibited)
    ax.text(0.04, 0.205, "Supported inferences", color=GREEN, fontsize=7.0, fontweight="bold", va="top")
    ax.text(0.04, 0.16, "Modality-specific acute response  •  partial GSK205 attenuation\nChronic IVDD association with broader matrix remodelling",
            fontsize=6.2, color=DARK, va="top")
    ax.text(0.55, 0.205, "Unsupported inferences", color=RUST, fontsize=7.0, fontweight="bold", va="top")
    ax.text(0.55, 0.16, "Single-channel necessity  •  diagnostic transfer  •  virtual-cell validation\nDrug efficacy, channel gating or disease causality from structure",
            fontsize=6.2, color=DARK, va="top")

    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.02)
    base = OUT / "Figure1_evidence_layered_study_design"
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
