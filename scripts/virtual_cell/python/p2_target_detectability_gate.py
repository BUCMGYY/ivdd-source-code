#!/usr/bin/env python3
"""P2/P1 prerequisite — per-donor target detectability gate, landed BEFORE any TRPV4/PIEZO1 result
is interpreted.

Rationale (binding): scTenifoldKnk can be forced to add a low-expressed target to the variable-gene
set, so "the algorithm produced an output" is NOT evidence that the target is reliably evaluable in
the input data. A target failing the predeclared gate is marked NOT_EVALUABLE and is never upgraded
because a run completed.

Per dataset AND per donor, restricted to the frozen matrix-remodelling NP state:
  nonzero cell count, detection fraction, pseudobulk raw count,
  membership of the WT (pre-knockout) network, WT network degree,
  and the predeclared gate verdict.
Output: results/P2_virtual_real_benchmark/target_detectability_gate.tsv (+ _summary.tsv)
"""
import warnings; warnings.simplefilter("ignore")
import os, glob, datetime
import numpy as np, pandas as pd, scanpy as sc
from scipy import sparse

P = "/path/to/user-home/ivdd_pipeline/virtual_cell_integration_20260816"
OUT = f"{P}/results/P2_virtual_real_benchmark"
NET = f"{OUT}/sctenifold_rerun/wt_networks"
TARGETS = ["TRPV4", "PIEZO1", "YAP1", "WWTR1"]
PRIMARY = {"TRPV4", "PIEZO1"}
# frozen gate (ANALYSIS_PLAN_FROZEN.md section 7)
MIN_CELLS, MIN_FRAC = 10, 0.01
def log(m): print(f"[{datetime.datetime.now(datetime.timezone.utc):%H:%M:%S}] {m}", flush=True)

def wt_tables(ds, target):
    """WT (pre-KO) degree from the pooled primary run only; None if that run has not finished."""
    f = glob.glob(f"{NET}/wt_degree_{ds}_{target}_pooled_seed*.csv")
    if not f:
        return None
    d = pd.read_csv(sorted(f)[0])
    # The percentile is the informative statistic: top-1% degree is 0 for the MEDIAN gene in these
    # networks (top-1% edges concentrate on a few hubs), so a target scoring 0 there is NOT by itself
    # evidence of network isolation. Both are reported.
    d["wt_weighted_degree_percentile"] = d.wt_weighted_degree.rank(pct=True) * 100
    return d.set_index("gene")[["wt_weighted_degree", "wt_top1pct_degree",
                                "wt_weighted_degree_percentile"]]

rows = []
for DS in ["GSE165722", "GSE244889"]:
    A = sc.read_h5ad(f"{P}/results/P0_audit/{DS}_corrected_counts.h5ad")
    ins = A.obs["matrix_remodelling_state"].astype(bool).values
    S = A[ins]
    X = sparse.csr_matrix(S.layers["counts"])
    donors = S.obs["donor"].astype(str).values
    var = list(S.var_names)
    log(f"{DS}: {S.n_obs} state cells, {len(set(donors))} donors")
    for t in TARGETS:
        wt = wt_tables(DS, t)
        if t not in var:
            rows.append(dict(dataset=DS, target=t, donor="ALL", n_state_cells=int(S.n_obs),
                             nonzero_cells=0, detection_fraction=0.0, pseudobulk_raw_count=0,
                             in_wt_network=False, wt_weighted_degree=np.nan, wt_top1pct_degree=np.nan,
                             passes_gate=False,
                             note="target absent from the state submatrix"))
            continue
        j = var.index(t)
        col = X[:, j]
        for d in sorted(set(donors)):
            m = donors == d
            sub = col[m]
            nz = int((sub > 0).sum()); n = int(m.sum())
            rows.append(dict(
                dataset=DS, target=t, donor=d, n_state_cells=n,
                nonzero_cells=nz, detection_fraction=nz / n if n else 0.0,
                pseudobulk_raw_count=float(sub.sum()),
                in_wt_network=bool(wt is not None and t in wt.index),
                wt_weighted_degree=float(wt.loc[t, "wt_weighted_degree"]) if (wt is not None and t in wt.index) else np.nan,
                wt_top1pct_degree=float(wt.loc[t, "wt_top1pct_degree"]) if (wt is not None and t in wt.index) else np.nan,
                wt_weighted_degree_percentile=round(float(wt.loc[t, "wt_weighted_degree_percentile"]), 1) if (wt is not None and t in wt.index) else np.nan,
                passes_gate=bool(nz >= MIN_CELLS and n and nz / n >= MIN_FRAC),
                note="" if wt is not None else "WT network not yet available (pooled run in progress)"))

G = pd.DataFrame(rows)
G["gate_definition"] = f">={MIN_CELLS} nonzero cells AND >={MIN_FRAC:.0%} of state cells, in >=half of donors"
G.to_csv(f"{OUT}/target_detectability_gate.tsv", sep="\t", index=False)

summ = []
for (ds, t), g in G[G.donor != "ALL"].groupby(["dataset", "target"]):
    npass, nd = int(g.passes_gate.sum()), len(g)
    verdict = "EVALUABLE" if npass >= np.ceil(nd / 2) else "NOT_EVALUABLE"
    summ.append(dict(dataset=ds, target=t, role="PRIMARY" if t in PRIMARY else "EXPLORATORY_ONLY",
                     donors_passing=f"{npass}/{nd}",
                     median_detection_fraction=round(float(g.detection_fraction.median()), 4),
                     total_nonzero_cells=int(g.nonzero_cells.sum()),
                     total_pseudobulk_count=float(g.pseudobulk_raw_count.sum()),
                     in_wt_network=bool(g.in_wt_network.any()),
                     wt_top1pct_degree=float(g.wt_top1pct_degree.dropna().iloc[0]) if g.wt_top1pct_degree.notna().any() else np.nan,
                     wt_weighted_degree_percentile=float(g.wt_weighted_degree_percentile.dropna().iloc[0]) if g.wt_weighted_degree_percentile.notna().any() else np.nan,
                     gate_verdict=verdict,
                     note="a completed scTenifoldKnk run never upgrades this verdict; the package can "
                          "force a low-expressed target into the variable-gene set"))
Sm = pd.DataFrame(summ)
Sm.to_csv(f"{OUT}/target_detectability_gate_summary.tsv", sep="\t", index=False)
print(Sm.to_string(index=False))
log("DETECTABILITY_GATE_DONE")
