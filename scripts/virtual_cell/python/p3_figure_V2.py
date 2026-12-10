#!/usr/bin/env python3
"""Supplementary Figure V2 — virtual-to-real perturbation benchmark.

Panels (task spec 5.3):
  a schematic separating virtual prediction from real perturbation ground truth
  b method x contrast primary-metric heatmap INCLUDING null/opposite cells
  c TRPV4-GSK205 transcriptome-wide concordance, pooled / t3 / t9 shown separately
  d PIEZO1: GSE269159 and GSE216445 shown separately and prominently caveated
  e top-K overlap curves against permutation intervals
  f baseline-normalised performance and model coverage

Null and opposite results are displayed, never hidden or softened. Donor/dataset is the inferential
unit; spreads over seeds/folds are labelled as resampling spread, not confidence intervals.
Outputs: SVG, PDF, 600-dpi TIFF, 300-dpi PNG + per-panel source-data CSV.
"""
import warnings; warnings.simplefilter("ignore")
import os, glob, json, datetime
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle, FancyBboxPatch

P = "/path/to/user-home/ivdd_pipeline/virtual_cell_integration_20260816"
R2 = f"{P}/results/P2_virtual_real_benchmark"
FIG = f"{P}/figures"; SRC = f"{FIG}/source_data"
os.makedirs(SRC, exist_ok=True)
plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.6, "savefig.bbox": "tight",
                     "font.family": "DejaVu Sans"})

MET = pd.read_csv(f"{R2}/benchmark_primary_metrics.csv")
TOPK = pd.read_csv(f"{R2}/benchmark_topk.csv")
fig = plt.figure(figsize=(7.2, 9.8))
gs = fig.add_gridspec(4, 2, height_ratios=[0.80, 1.5, 1.0, 1.0], hspace=0.72, wspace=0.34)

# ---------------------------------------------------------------- a schematic
axa = fig.add_subplot(gs[0, :]); axa.axis("off")
def box(x, y, w, h, txt, fc, ax=axa, fs=5.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012", fc=fc, ec="0.3", lw=0.6))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, linespacing=1.35)
box(0.005, 0.56, 0.225, 0.40, "VIRTUAL\nscRNA-seq NP state\nGSE165722 / GSE244889\nin silico knockout", "#DEEBF7", fs=5.0)
box(0.005, 0.06, 0.225, 0.40, "REAL\nGSE269159 pig chondrocytes\nload x GSK205 / siPIEZO1\nground truth", "#FEE0D2", fs=5.0)
box(0.30, 0.31, 0.20, 0.40, "one-to-one\northologue map\nEnsembl r116\nhuman ENSG key", "#F0F0F0", fs=5.0)
box(0.565, 0.31, 0.20, 0.40, "UNSIGNED\nmagnitude\nagreement only", "#EFEDF5", fs=5.0)
box(0.825, 0.31, 0.17, 0.40, "no direction\nno causal\nclaim", "#FDE0DD", fs=5.0)
for xy in [((0.232, 0.76), (0.30, 0.60)), ((0.232, 0.26), (0.30, 0.42)),
           ((0.502, 0.51), (0.563, 0.51)), ((0.767, 0.51), (0.823, 0.51))]:
    axa.add_patch(FancyArrowPatch(xy[0], xy[1], arrowstyle="->", mutation_scale=6, lw=0.7, color="0.3"))
axa.text(0.5, -0.10, "virtual prediction and real perturbation are never merged; GSE269159 remains "
         "within-dataset characterization", ha="center", fontsize=5.0, style="italic", color="0.35")
axa.set_xlim(0, 1); axa.set_ylim(-0.16, 1.0)
axa.set_title("a  design: virtual prediction vs real perturbation ground truth",
              loc="left", fontweight="bold", fontsize=8)

# ---------------------------------------------------------------- b Family-A heatmap incl. null/opposite and unavailable methods
axb = fig.add_subplot(gs[1, :])
H = MET[(MET.status == "EVALUATED") & (MET.multiplicity_family == "A")].copy()
H["row"] = H.model.str.replace("_", " ") + " | " + H.virtual_dataset + " | " + H.target
H["col"] = H.observed_dataset
piv = H.pivot_table(index="row", columns="col", values="primary_value", aggfunc="first")
piv.to_csv(f"{SRC}/V2b_primary_metric_heatmap.csv")
vmax = float(np.nanmax(np.abs(piv.values)))
im = axb.imshow(piv.values, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
axb.set_xticks(range(piv.shape[1])); axb.set_xticklabels(piv.columns, rotation=90, fontsize=4.6)
axb.set_yticks(range(piv.shape[0])); axb.set_yticklabels(piv.index, fontsize=4.4)
for i in range(piv.shape[0]):
    for j in range(piv.shape[1]):
        v = piv.values[i, j]
        if v == v:
            axb.text(j, i, f"{v:+.3f}", ha="center", va="center", fontsize=3.3,
                     color="white" if abs(v) > vmax * 0.6 else "0.15")
cb = fig.colorbar(im, ax=axb, fraction=0.018, pad=0.01); cb.ax.tick_params(labelsize=5)
cb.set_label("Spearman (unsigned magnitude)", fontsize=5.5)
axb.set_title("b  Family-A primary metric — null and opposite cells retained",
               loc="left", fontweight="bold", fontsize=8, pad=13)
axb.text(0, 1.012, "M2 Geneformer = SCALAR_ONLY; M4 scGPT/GenKI = NOT_EVALUABLE; "
         "B1 matched-target profiles = NOT_EVALUABLE_PROFILE_ABSENT. Panel f uses a strict common universe.",
         transform=axb.transAxes, fontsize=4.3, color="0.35", va="bottom")

# ---------------------------------------------------------------- c TRPV4 pooled / t3 / t9
axc = fig.add_subplot(gs[2, 0])
rows = []
for ds in ["GSE165722", "GSE244889"]:
    p = MET[(MET.model == "M1_scTenifoldKnk") & (MET.virtual_dataset == ds) & (MET.target == "TRPV4") &
            (MET.run_mode == "pooled") & (MET.seed.astype(str) == str(20260816)) &
            (MET.observed_dataset == "GSE269159")]
    for label, marker in [("joint", "joint"), ("t3", "[t3]"), ("t9", "[t9]")]:
        hit = p[p.contrast.str.contains(marker, regex=False, na=False)]
        if len(hit): rows.append(dict(dataset=ds, contrast=label, rho=float(hit.primary_value.iloc[0]),
                                      n_sig=int(hit.n_observed_FDR_sig.iloc[0])))
Cc = pd.DataFrame(rows); Cc.to_csv(f"{SRC}/V2c_TRPV4_by_timepoint.csv", index=False)
w = 0.26
for j, ds in enumerate(["GSE165722", "GSE244889"]):
    s = Cc[Cc.dataset == ds]
    for i, c in enumerate(["joint", "t3", "t9"]):
        r = s[s.contrast == c]
        if not len(r): continue
        v = float(r.rho.iloc[0])
        axc.bar(i + (j - 0.5) * w, v, width=w * 0.85,
                color="#B2182B" if j == 0 else "#2166AC", edgecolor="0.2", linewidth=0.4)
        axc.text(i + (j - 0.5) * w, v + (0.002 if v >= 0 else -0.004), f"n_sig={int(r.n_sig.iloc[0])}",
                 ha="center", fontsize=4.2, va="bottom" if v >= 0 else "top")
axc.axhline(0, color="0.2", lw=0.6)
axc.set_xticks(range(3)); axc.set_xticklabels(["joint", "t3", "t9"], fontsize=6)
axc.set_ylabel("Spearman vs |observed effect|", fontsize=6)
axc.legend(handles=[Rectangle((0, 0), 1, 1, fc="#B2182B"), Rectangle((0, 0), 1, 1, fc="#2166AC")],
           labels=["GSE165722", "GSE244889"], fontsize=5, frameon=False)
axc.set_title("c  TRPV4–GSK205, contrasts separate", loc="left",
              fontweight="bold", fontsize=8)
for sp in ("top", "right"): axc.spines[sp].set_visible(False)

# ---------------------------------------------------------------- d PIEZO1, two sources separate
axd = fig.add_subplot(gs[2, 1])
G216 = json.load(open(f"{R2}/GSE216445_status.json"))
pz = MET[(MET.model == "M1_scTenifoldKnk") & (MET.target == "PIEZO1") &
         (MET.run_mode == "pooled") & (MET.seed.astype(str) == str(20260816)) &
         (MET.contrast_role == "primary")].copy()
pz[["virtual_dataset", "observed_dataset", "target", "primary_value", "ci95_low", "ci95_high",
    "p_BH_family_A", "n_universe", "n_observed_FDR_sig"]].to_csv(
     f"{SRC}/V2d_PIEZO1_sources.csv", index=False)
for i, (_, r) in enumerate(pz.iterrows()):
    color = "#B2182B" if r.observed_dataset == "GSE269159" else "#2166AC"
    axd.bar(i, r.primary_value, width=0.5, color=color, edgecolor="0.2", lw=0.4)
    axd.errorbar(i, r.primary_value,
                 yerr=[[r.primary_value-r.ci95_low], [r.ci95_high-r.primary_value]],
                 fmt="none", ecolor="0.2", lw=0.6, capsize=2)
    axd.text(i, r.primary_value + 0.002, f"{r.primary_value:+.3f}", ha="center", fontsize=5)
axd.axhline(0, color="0.2", lw=0.6)
axd.set_xticks(range(len(pz)))
axd.set_xticklabels([f"{r.virtual_dataset[3:]} model\n{r.observed_dataset} real" for _, r in pz.iterrows()],
                    fontsize=4.4)
axd.set_ylabel("Spearman vs |observed effect|", fontsize=6)
axd.text(0.02, 0.98, f"GSE216445: {G216['n_one_to_one_human_orthologues']:,} genes; no unloaded arm",
         transform=axd.transAxes, ha="left", va="top", fontsize=4.2, color="#8B0000")
axd.set_title("d  PIEZO1: sources reported separately", loc="left", fontweight="bold", fontsize=8)
for sp in ("top", "right"): axd.spines[sp].set_visible(False)

# ---------------------------------------------------------------- e top-K vs permutation interval
axe = fig.add_subplot(gs[3, 0])
K = TOPK[(TOPK.model == "M1_scTenifoldKnk") & (TOPK.run_mode == "pooled") &
         (TOPK.contrast_role == "primary")]
K.to_csv(f"{SRC}/V2e_topk_curves.csv", index=False)
for (ds, tg, ods), g in K.groupby(["virtual_dataset", "target", "observed_dataset"]):
    g = g.sort_values("K")
    line, = axe.plot(g.K, g.overlap, marker="o", ms=2.2, lw=0.75, label=f"{ds[3:]} {tg}/{ods[3:]}")
    axe.fill_between(g.K, g.permutation_p2_5, g.permutation_p97_5,
                     color=line.get_color(), alpha=0.10, lw=0)
Ks = sorted(K.K.unique())
axe.set_xscale("log"); axe.set_xticks(Ks); axe.set_xticklabels(Ks, fontsize=5.5)
axe.set_xlabel("K", fontsize=6); axe.set_ylabel("top-K overlap", fontsize=6)
axe.legend(fontsize=4.2, frameon=False, loc="upper left")
axe.set_title("e  top-K overlap vs permutation interval", loc="left", fontweight="bold", fontsize=8)
for sp in ("top", "right"): axe.spines[sp].set_visible(False)

# ---------------------------------------------------------------- f baseline-normalised + coverage
axf = fig.add_subplot(gs[3, 1])
CU = pd.read_csv(f"{R2}/benchmark_M1_vs_B2_common_universe.csv")
wide = CU.pivot_table(index=["virtual_dataset", "target", "observed_dataset", "contrast", "n_common_universe"],
                      columns="model", values="spearman").reset_index()
wide["M1_minus_B2"] = wide.M1 - wide.B2
wide.to_csv(f"{SRC}/V2f_baseline_normalised.csv", index=False)
labels = [f"{r.virtual_dataset[3:]} {r.target}\nreal {r.observed_dataset[3:]}" for r in wide.itertuples()]
x = np.arange(len(labels))
axf.bar(x, wide.M1_minus_B2, width=0.60, color=np.where(wide.M1_minus_B2 >= 0, "#4A1486", "#9E9AC8"),
        edgecolor="0.2", lw=0.4)
axf.axhline(0, color="0.2", lw=0.6)
axf.set_xticks(x); axf.set_xticklabels(labels, fontsize=5)
axf.set_ylabel("M1 minus B2 Spearman\n(strict common universe)", fontsize=6)
cov_txt = ("model coverage: M1 2,000 HVG + target · B2 all genes >=1% detection · "
           "M2 SCALAR_ONLY · M4 NOT_EVALUABLE")
axf.text(0, -0.34, cov_txt, transform=axf.transAxes, fontsize=4.0, color="0.3")
axf.set_title("f  performance above coexpression baseline and coverage", loc="left",
              fontweight="bold", fontsize=8)
for sp in ("top", "right"): axf.spines[sp].set_visible(False)

for ext, kw in [("svg", {}), ("pdf", {}), ("png", dict(dpi=300)), ("tiff", dict(dpi=600))]:
    fig.savefig(f"{FIG}/Supplementary_Figure_V2.{ext}", **kw)
plt.close(fig)
print("V2 written:", sorted(os.path.basename(f) for f in glob.glob(f"{FIG}/Supplementary_Figure_V2.*")))
print("source data:", sorted(os.path.basename(f) for f in glob.glob(f"{SRC}/V2*.csv")))
