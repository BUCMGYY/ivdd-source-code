#!/usr/bin/env python3
"""Supplementary Figure V1 — scPRINT network context.

Panels (task spec 5.2):
  a dataset/donor/state flow and coverage
  b predefined NP identity / matrix-remodelling / mechanosensor dot plot
  c CompressionCore20 + context-module network, edge opacity = STABILITY (not decoration)
  d observed module coherence vs 1000 matched random modules
  e leave-one-donor-out and cross-dataset stability
  f PIEZO1/TRPV4/YAP1/WWTR1 donor-level detectability and model coverage

Every panel writes its own source-data CSV. Donor/dataset is the inferential unit; where a spread is
shown it is a 95% CI over donors, never SEM over cells.
Outputs: SVG, PDF, 600-dpi TIFF, 300-dpi PNG.
"""
import warnings; warnings.simplefilter("ignore")
import os, json, glob, datetime
import numpy as np, pandas as pd, scanpy as sc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy import sparse

P = "/path/to/user-home/ivdd_pipeline/virtual_cell_integration_20260816"
R1 = f"{P}/results/P1_scprint"
FIG = f"{P}/figures"; SRC = f"{FIG}/source_data"
os.makedirs(SRC, exist_ok=True)
plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                     "ytick.major.width": 0.6, "savefig.bbox": "tight", "font.family": "DejaVu Sans"})
C_STATE, C_OTHER = "#B2182B", "#4393C3"

fig = plt.figure(figsize=(7.2, 10.4))
gs = fig.add_gridspec(4, 2, height_ratios=[1.15, 1.55, 1.15, 1.0], hspace=0.62, wspace=0.34)

# ---------------------------------------------------------------- a
axa = fig.add_subplot(gs[0, 0])
cov = pd.read_csv(f"{R1}/gene_coverage_by_donor.csv")
flow = (cov[cov.module == "CompressionCore20"].groupby(["dataset", "cell_group", "donor"])
        .n_cells.first().reset_index())
flow.to_csv(f"{SRC}/V1a_dataset_donor_state_flow.csv", index=False)
ds_order = ["GSE165722", "GSE244889"]
w = 0.38
for i, ds in enumerate(ds_order):
    for j, grp in enumerate(["matrix_remodelling", "other_NP"]):
        s = flow[(flow.dataset == ds) & (flow.cell_group == grp)].sort_values("donor")
        bottom = 0
        for _, r in s.iterrows():
            axa.bar(i + (j - 0.5) * w, r.n_cells, width=w * 0.9, bottom=bottom,
                    color=C_STATE if grp == "matrix_remodelling" else C_OTHER,
                    edgecolor="white", linewidth=0.4)
            bottom += r.n_cells
axa.set_xticks(range(len(ds_order))); axa.set_xticklabels(ds_order, fontsize=6)
axa.set_ylabel("cells (stacked by donor)", fontsize=6.5)
axa.set_title("a  dataset / donor / state flow", loc="left", fontweight="bold", fontsize=8)
axa.legend(handles=[Rectangle((0, 0), 1, 1, fc=C_STATE), Rectangle((0, 0), 1, 1, fc=C_OTHER)],
           labels=["matrix-remodelling", "other NP"], fontsize=5.5, frameon=False, loc="upper left")
for sp in ("top", "right"): axa.spines[sp].set_visible(False)

# ---------------------------------------------------------------- b
axb = fig.add_subplot(gs[0, 1])
MOD = pd.read_csv(f"{P}/preregistration/PREDECLARED_GENE_SETS.csv")
rows = []
for DS in ds_order:
    A = sc.read_h5ad(f"{P}/results/P0_audit/{DS}_corrected_counts.h5ad")
    st = A.obs["matrix_remodelling_state"].astype(bool).values
    for grp, m in [("matrix_remodelling", st), ("other_NP", ~st)]:
        S = A[m]; Xc = sparse.csr_matrix(S.layers["counts"]); Xn = sparse.csr_matrix(S.X)
        det = np.asarray((Xc > 0).sum(0)).ravel() / S.n_obs
        mu = np.asarray(Xn.mean(0)).ravel()
        vn = {g: i for i, g in enumerate(S.var_names)}
        for mod in ["NP_identity", "Matrix_remodelling", "Mechanosensor_YAP_ECM"]:
            for g in sorted(set(MOD[MOD.set_id == mod].gene)):
                if g in vn:
                    rows.append(dict(dataset=DS, cell_group=grp, module=mod, gene=g,
                                     detection_fraction=float(det[vn[g]]), mean_lognorm=float(mu[vn[g]])))
D = pd.DataFrame(rows); D.to_csv(f"{SRC}/V1b_module_dotplot.csv", index=False)
sub = D[D.dataset == "GSE244889"]
genes = sub.drop_duplicates("gene").sort_values(["module", "gene"]).gene.tolist()
for j, grp in enumerate(["matrix_remodelling", "other_NP"]):
    s = sub[sub.cell_group == grp].set_index("gene").reindex(genes)
    axb.scatter([j] * len(genes), range(len(genes)), s=s.detection_fraction.values * 42,
                c=s.mean_lognorm.values, cmap="viridis", vmin=0, vmax=float(sub.mean_lognorm.quantile(.95)),
                edgecolors="none")
axb.set_yticks(range(len(genes))); axb.set_yticklabels(genes, fontsize=4.9)
axb.set_xticks([0, 1]); axb.set_xticklabels(["state", "other"], fontsize=6)
axb.set_xlim(-0.55, 1.55)
axb.set_title("b  predeclared modules (GSE244889)", loc="left", fontweight="bold", fontsize=8)
axb.invert_yaxis()
for sp in ("top", "right"): axb.spines[sp].set_visible(False)

# ---------------------------------------------------------------- c
axc = fig.add_subplot(gs[1, :])
loaded = []
for sd in (11, 23, 37):
    zz = np.load(f"{R1}/networks/grn_GSE244889_full-matrix_remodelling_seed{sd}.npz", allow_pickle=True)
    loaded.append((np.asarray(zz["network"], float), [str(x) for x in zz["symbols"]]))
syms = sorted(set.intersection(*(set(si) for _, si in loaded)))
matrices, sets = [], []
for Mi, si in loaded:
    p = {g: i for i, g in enumerate(si)}; idx = [p[g] for g in syms]
    S = Mi[np.ix_(idx, idx)]; S = (S + S.T) / 2; np.fill_diagonal(S, np.nan)
    matrices.append(S)
    iu = np.triu_indices(len(syms), 1); v = S[iu]
    pairs = [tuple(sorted((syms[i], syms[j]))) for i, j in zip(*iu)]
    order = sorted(range(len(pairs)), key=lambda i: (-v[i], pairs[i]))
    k = int(np.ceil(len(pairs) * 0.01))
    sets.append(set(pairs[i] for i in order[:k]))
M = np.nanmean(np.stack(matrices), axis=0)
pos_i = {s: i for i, s in enumerate(syms)}
mods = {m: [g for g in sorted(set(MOD[MOD.set_id == m].gene)) if g in pos_i]
        for m in ["CompressionCore20", "Mechanosensor_YAP_ECM", "Matrix_remodelling"]}
colors = {"CompressionCore20": "#B2182B", "Mechanosensor_YAP_ECM": "#2166AC", "Matrix_remodelling": "#1B7837"}
coords, edge_rows = {}, []
ang0 = 0
for mi, (m, gl) in enumerate(mods.items()):
    for k2, g in enumerate(gl):
        a = 2 * np.pi * (ang0 + k2) / sum(len(v) for v in mods.values())
        coords[g] = (np.cos(a), np.sin(a))
    ang0 += len(gl)
allg = [g for v in mods.values() for g in v]
for i in range(len(allg)):
    for j in range(i + 1, len(allg)):
        gi, gj = allg[i], allg[j]
        pair = tuple(sorted((gi, gj)))
        w_ = M[pos_i[gi], pos_i[gj]]
        stab = np.mean([pair in s for s in sets])
        edge_rows.append(dict(gene_i=pair[0], gene_j=pair[1], reciprocal_mean_weight=float(w_),
                              stability_across_seeds=float(stab), n_seed_networks=3))
        if stab > 0:
            axc.plot(*zip(coords[gi], coords[gj]), color="0.35", lw=0.3 + 0.95 * stab,
                     alpha=0.08 + 0.55 * stab, zorder=1, solid_capstyle="round")
pd.DataFrame(edge_rows).to_csv(f"{SRC}/V1c_network_edges.csv", index=False)
for m, gl in mods.items():
    xs = [coords[g][0] for g in gl]; ys = [coords[g][1] for g in gl]
    axc.scatter(xs, ys, s=16, c=colors[m], zorder=3, edgecolors="white", linewidths=0.4, label=m)
for g, (x, y) in coords.items():
    ang = np.degrees(np.arctan2(y, x))
    ha = "left" if -90 <= ang <= 90 else "right"
    rot = ang if -90 <= ang <= 90 else ang + 180
    axc.text(x * 1.07, y * 1.07, g, fontsize=4.3, ha=ha, va="center",
             rotation=rot, rotation_mode="anchor")
axc.set_xlim(-1.62, 1.62); axc.set_ylim(-1.32, 1.32); axc.axis("off"); axc.set_aspect("equal")
axc.legend(fontsize=5, frameon=False, loc="lower left", bbox_to_anchor=(-0.02, -0.02),
           markerscale=0.9, handletextpad=0.4)
axc.set_title("c  module network, edge opacity = stability across 3 seeds (not decorative)",
              loc="left", fontweight="bold", fontsize=8)

# ---------------------------------------------------------------- d
axd = fig.add_subplot(gs[2, 0])
ST = pd.read_csv(f"{R1}/module_network_statistics.csv")
NU = pd.read_csv(f"{R1}/random_module_nulls.csv")
k = ST[(ST.statistic == "within_module_coherence") & (ST.module == "CompressionCore20") &
       ST.analysis_role.str.startswith("seed_aggregated")]
k.to_csv(f"{SRC}/V1d_coherence_vs_null.csv", index=False)
labels, xs = [], []
for i, (_, r) in enumerate(k.iterrows()):
    nl = NU[(NU.analysis_id == r.analysis_id) & (NU.hypothesis == "H1.1")].value.values
    parts = axd.violinplot([nl], positions=[i], widths=0.7, showextrema=False)
    for pc in parts["bodies"]: pc.set_facecolor("0.75"); pc.set_alpha(0.8)
    axd.scatter([i], [r.observed], color=C_STATE if r.cell_group == "matrix_remodelling" else C_OTHER,
                s=22, zorder=3)
    axd.text(i, r.observed * 1.06, f"z={r.z:.1f}", ha="center", fontsize=5)
    labels.append(f"{r.dataset[3:]}\n{'state' if r.cell_group=='matrix_remodelling' else 'other'}")
    xs.append(i)
axd.set_xticks(xs); axd.set_xticklabels(labels, fontsize=5)
axd.set_ylabel("within-module coherence", fontsize=6.5)
axd.set_title("d  CompressionCore20 vs matched nulls", loc="left",
              fontweight="bold", fontsize=8)
for sp in ("top", "right"): axd.spines[sp].set_visible(False)

# ---------------------------------------------------------------- e
axe = fig.add_subplot(gs[2, 1])
ES = pd.read_csv(f"{R1}/edge_stability_all.csv")
ES.to_csv(f"{SRC}/V1e_edge_stability.csv", index=False)
lab = [f"{r.dataset.replace('GSE','')}\n{r.resample_unit[:12]}" for _, r in ES.iterrows()]
axe.bar(range(len(ES)), ES.stable_over_topk, color=["0.45"] * len(ES), width=0.62)
for i, (_, r) in enumerate(ES.iterrows()):
    axe.text(i, r.stable_over_topk + 0.02, f"{r.stable_over_topk:.2f}", ha="center", fontsize=5)
axe.set_xticks(range(len(ES))); axe.set_xticklabels(lab, fontsize=4.6)
axe.set_ylabel("stable edges / top-1% set", fontsize=5.8)
axe.set_ylim(0, 1.0)
axe.set_title("e  edge stability", loc="left", fontweight="bold", fontsize=8)
for sp in ("top", "right"): axe.spines[sp].set_visible(False)

# ---------------------------------------------------------------- f
axf = fig.add_subplot(gs[3, :])
tg = cov[cov.gene.isin(["PIEZO1", "TRPV4", "YAP1", "WWTR1"]) & (cov.cell_group == "matrix_remodelling")].copy()
tg["model_coverage"] = tg.in_scprint_vocabulary.astype(bool)
tg.to_csv(f"{SRC}/V1f_target_detectability.csv", index=False)
order = ["PIEZO1", "TRPV4", "YAP1", "WWTR1"]
for i, g in enumerate(order):
    for j, ds in enumerate(ds_order):
        s = tg[(tg.gene == g) & (tg.dataset == ds)]
        x = i + (j - 0.5) * 0.34
        v = s.detection_fraction.values
        axf.scatter([x] * len(v), v, s=9, alpha=0.75,
                    color=C_STATE if j == 0 else C_OTHER, zorder=3, edgecolors="none")
        if len(v) > 1:
            mu = v.mean(); ci = 1.96 * v.std(ddof=1) / np.sqrt(len(v))
            axf.errorbar(x, mu, yerr=ci, fmt="_", color="k", lw=0.8, capsize=2, markersize=9, zorder=4)
axf.axhline(0.01, ls=":", lw=0.7, color="0.4")
axf.text(3.52, 0.0115, "gate 1%", fontsize=5, color="0.45")
axf.set_xticks(range(len(order))); axf.set_xticklabels(order, fontsize=6.5)
axf.set_ylabel("detection fraction per donor", fontsize=6.5); axf.set_yscale("log")
axf.legend(handles=[Rectangle((0, 0), 1, 1, fc=C_STATE), Rectangle((0, 0), 1, 1, fc=C_OTHER)],
           labels=ds_order, fontsize=5.5, frameon=False, loc="upper left", ncol=2)
axf.set_title("f  target detectability and model coverage (all four targets in vocabulary)",
               loc="left", fontweight="bold", fontsize=8)
for sp in ("top", "right"): axf.spines[sp].set_visible(False)

for ext, kw in [("svg", {}), ("pdf", {}), ("png", dict(dpi=300)), ("tiff", dict(dpi=600))]:
    fig.savefig(f"{FIG}/Supplementary_Figure_V1.{ext}", **kw)
plt.close(fig)
print("V1 written:", sorted(os.path.basename(f) for f in glob.glob(f"{FIG}/Supplementary_Figure_V1.*")))
print("source data:", sorted(os.path.basename(f) for f in glob.glob(f"{SRC}/V1*.csv")))
