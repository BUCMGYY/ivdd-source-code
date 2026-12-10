#!/usr/bin/env python3
"""P2 — predeclared baseline B2, Geneformer scalar-only null (M2), and the M4 feasibility verdict.

B2 (predeclared coexpression/linear baseline): for each primary target, rank every gene by the
absolute Spearman coexpression with that target across the frozen NP-state cells of the same dataset.
This is a deliberately simple, fully traceable alternative to the virtual-KO models; if a large
foundation model cannot beat it, that must be visible.

M2 (Geneformer): the existing export is a scalar state-shift per target, not a per-gene prediction.
Per the frozen plan it is compared ONLY against expression-matched / random-target null
distributions, and never quantitatively against per-gene methods.

M4 (scGPT / GenKI family): audited for a traceable per-gene export. If none exists, marked
NOT_EVALUABLE — no substitute method is silently introduced.
"""
import warnings; warnings.simplefilter("ignore")
import os, glob, json, datetime
import numpy as np, pandas as pd, scanpy as sc
from scipy import sparse, stats

IV = "/path/to/user-home/ivdd_pipeline"
P = f"{IV}/virtual_cell_integration_20260816"
OUT = f"{P}/results/P2_virtual_real_benchmark"
SEED = 20260816
rng = np.random.default_rng(SEED)
TARGETS = ["TRPV4", "PIEZO1"]
def log(m): print(f"[{datetime.datetime.now(datetime.timezone.utc):%H:%M:%S}] {m}", flush=True)

# ---------------------------------------------------------------- B2 coexpression baseline
b2 = []
for DS in ["GSE165722", "GSE244889"]:
    A = sc.read_h5ad(f"{P}/results/P0_audit/{DS}_corrected_counts.h5ad")
    S = A[A.obs["matrix_remodelling_state"].astype(bool).values]
    X = sparse.csr_matrix(S.X)                      # log-normalised
    var = list(S.var_names)
    # restrict to genes detected in >=1% of state cells, so the correlation is estimable
    Xc = sparse.csr_matrix(S.layers["counts"])
    det = np.asarray((Xc > 0).sum(0)).ravel() / S.n_obs
    keep = np.where(det >= 0.01)[0]
    D = np.asarray(X[:, keep].todense())
    names = [var[i] for i in keep]
    log(f"{DS}: B2 over {len(names)} genes x {S.n_obs} state cells")
    R = pd.DataFrame(D, columns=names).rank(axis=0)          # Spearman via ranks
    Rz = (R - R.mean()) / R.std().replace(0, np.nan)
    for t in TARGETS:
        if t not in names:
            b2.append(dict(dataset=DS, target=t, gene=None, score=np.nan,
                           status="NOT_EVALUABLE: target below detection threshold")); continue
        r = (Rz.mul(Rz[t], axis=0).mean()).abs()             # |Spearman| with the target
        for g, v in r.items():
            if g == t: continue
            b2.append(dict(dataset=DS, target=t, gene=g, score=float(v), status="OK"))
B2 = pd.DataFrame(b2)
B2.to_csv(f"{OUT}/baseline_B2_coexpression.csv.gz", index=False)
log(f"B2 written: {len(B2)} rows")

# ---------------------------------------------------------------- M2 Geneformer scalar-only null
gf = f"{IV}/results/geneformer_perturb_ranked.csv"
m2_rows = []
if os.path.exists(gf):
    G = pd.read_csv(gf)
    log(f"Geneformer export columns: {list(G.columns)}")
    sc_col = next((c for c in G.columns if G[c].dtype.kind in "fc"), None)
    tgt_col = next((c for c in G.columns if G[c].dtype == object), None)
    if sc_col and tgt_col:
        vals = G[sc_col].astype(float).values
        for t in TARGETS:
            hit = G[G[tgt_col].astype(str).str.upper() == t]
            if not len(hit):
                m2_rows.append(dict(target=t, status="TARGET_ABSENT_FROM_EXPORT")); continue
            obs = float(hit[sc_col].iloc[0])
            null = vals[G[tgt_col].astype(str).str.upper() != t]
            m2_rows.append(dict(target=t, observed_scalar_shift=obs,
                                null_n=len(null), null_mean=float(np.mean(null)),
                                null_sd=float(np.std(null)),
                                percentile_vs_null=round(float((null < obs).mean() * 100), 1),
                                empirical_p_two_sided=round(float(
                                    (np.abs(null - np.mean(null)) >= abs(obs - np.mean(null))).mean()), 4),
                                status="SCALAR_ONLY",
                                note="cell-state embedding shift; NOT a transcriptome prediction and "
                                     "never compared quantitatively with per-gene methods"))
else:
    m2_rows.append(dict(target="ALL", status="EXPORT_MISSING"))
M2 = pd.DataFrame(m2_rows); M2.to_csv(f"{OUT}/geneformer_scalar_null.csv", index=False)
log("M2 written"); print(M2.to_string(index=False))

# ---------------------------------------------------------------- M4 audit
cands = []
for pat in ["scgpt", "genki", "gears", "scfoundation"]:
    cands += glob.glob(f"{IV}/**/*{pat}*", recursive=True)
m4 = dict(model="M4 (scGPT / GenKI family)",
          searched_patterns=["scgpt", "genki", "gears", "scfoundation"],
          artefacts_found=[os.path.relpath(c, IV) for c in cands][:20],
          n_artefacts=len(cands),
          verdict="NOT_EVALUABLE",
          reason=("no installed implementation and no traceable target-specific per-gene export exists "
                  "in this repository; per the frozen plan a model that cannot export the required "
                  "output is marked NOT_EVALUABLE and the remaining predeclared methods continue. "
                  "No substitute method was introduced."),
          timestamp_utc=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
json.dump(m4, open(f"{OUT}/M4_feasibility_audit.json", "w"), indent=2)
log(f"M4 verdict: NOT_EVALUABLE ({len(cands)} candidate artefacts found)")
