#!/usr/bin/env python3
"""P1 step 1 — donor-level coverage and model-vocabulary detectability, per dataset.

This is the gate the frozen plan requires BEFORE any module statistic is computed:
  * module-level statistics require >=80% of the module present in the scPRINT vocabulary;
  * a target is interpretable only if detected in >=10 cells AND >=1% of cells in >=half of
    eligible donors.
If coverage is insufficient the affected module/target is reported as such and the stage STOPS for
it — no silent substitution, no placeholder.

Only the corrected donor-labelled h5ad objects are used. GSE199866 is not touched.
Output: results/P1_scprint/gene_coverage_by_donor.csv
"""
import warnings; warnings.simplefilter("ignore")
import os, sys, json, datetime
import numpy as np, pandas as pd, scanpy as sc
from scipy import sparse

P = "/path/to/user-home/ivdd_pipeline/virtual_cell_integration_20260816"
OUT = f"{P}/results/P1_scprint"; os.makedirs(OUT, exist_ok=True)
CKPT = f"{P}/environment/checkpoints/official_medium_v1.ckpt"
MIN_CELLS, MIN_FRAC, MIN_COVERAGE = 10, 0.01, 0.80
def log(m): print(f"[{datetime.datetime.now(datetime.timezone.utc):%H:%M:%S}] {m}", flush=True)

MOD = pd.read_csv(f"{P}/preregistration/PREDECLARED_GENE_SETS.csv")
MODULES = {k: sorted(set(g.gene)) for k, g in MOD.groupby("set_id")}
log("modules: " + ", ".join(f"{k}({len(v)})" for k, v in MODULES.items()))

# scPRINT vocabulary (Ensembl gene IDs) — read from the adopted checkpoint
vocab = set(json.load(open(f"{OUT}/scprint_vocabulary.json")))   # exported once from the adopted ckpt
log(f"scPRINT vocabulary: {len(vocab)} Ensembl gene IDs")

S2E = pd.read_csv(f"{P}/results/P2_virtual_real_benchmark/human_symbol_to_ensembl_bionty.csv").dropna()
n = S2E.groupby("symbol").ensembl_gene_id.nunique()
S2E = dict(zip(*S2E[S2E.symbol.isin(n[n == 1].index)][["symbol", "ensembl_gene_id"]].values.T))

rows, cov_rows, blockers = [], [], []
for DS in ["GSE165722", "GSE244889"]:
    A = sc.read_h5ad(f"{P}/results/P0_audit/{DS}_corrected_counts.h5ad")
    state = A.obs["matrix_remodelling_state"].astype(bool).values
    donors = A.obs["donor"].astype(str).values
    X = sparse.csr_matrix(A.layers["counts"])
    var = list(A.var_names)
    vidx = {g: i for i, g in enumerate(var)}
    log(f"{DS}: {A.n_obs} cells ({state.sum()} state), {len(set(donors))} donors, {len(var)} genes")

    for mod, genes in MODULES.items():
        in_matrix = [g for g in genes if g in vidx]
        ens = {g: S2E.get(g) for g in genes}
        in_vocab = [g for g in genes if ens.get(g) in vocab]
        both = [g for g in genes if g in vidx and ens.get(g) in vocab]
        cov_vocab = len(in_vocab) / len(genes)
        cov_both = len(both) / len(genes)
        cov_rows.append(dict(dataset=DS, module=mod, n_module_genes=len(genes),
                             n_in_expression_matrix=len(in_matrix),
                             n_in_scprint_vocabulary=len(in_vocab), n_in_both=len(both),
                             coverage_vocabulary=round(cov_vocab, 4),
                             coverage_matrix_and_vocabulary=round(cov_both, 4),
                             meets_80pct_rule=bool(cov_both >= MIN_COVERAGE),
                             missing_genes=";".join(sorted(set(genes) - set(both)))))
        if cov_both < MIN_COVERAGE:
            blockers.append(f"{DS}/{mod}: coverage {cov_both:.0%} < 80% -> module statistics not computed")

    # per-donor, per-module-gene detectability, in BOTH cell groups
    for grp, mask in [("matrix_remodelling", state), ("other_NP", ~state)]:
        for d in sorted(set(donors)):
            m = (donors == d) & mask
            n_cells = int(m.sum())
            if n_cells == 0: continue
            for mod, genes in MODULES.items():
                for g in genes:
                    if g not in vidx:
                        rows.append(dict(dataset=DS, cell_group=grp, donor=d, module=mod, gene=g,
                                         in_expression_matrix=False, in_scprint_vocabulary=S2E.get(g) in vocab,
                                         n_cells=n_cells, nonzero_cells=0, detection_fraction=0.0,
                                         pseudobulk_raw_count=0.0, passes_detectability=False))
                        continue
                    col = X[m][:, vidx[g]]
                    nz = int((col > 0).sum())
                    rows.append(dict(dataset=DS, cell_group=grp, donor=d, module=mod, gene=g,
                                     in_expression_matrix=True, in_scprint_vocabulary=S2E.get(g) in vocab,
                                     n_cells=n_cells, nonzero_cells=nz,
                                     detection_fraction=round(nz / n_cells, 5),
                                     pseudobulk_raw_count=float(col.sum()),
                                     passes_detectability=bool(nz >= MIN_CELLS and nz / n_cells >= MIN_FRAC)))

C = pd.DataFrame(rows)
C["gate_definition"] = f">={MIN_CELLS} nonzero cells AND >={MIN_FRAC:.0%} of cells"
C.to_csv(f"{OUT}/gene_coverage_by_donor.csv", index=False)
V = pd.DataFrame(cov_rows)
V.to_csv(f"{OUT}/module_vocabulary_coverage.csv", index=False)
print("\n" + V.to_string(index=False))

# target-level gate in the state cells (spec 3.3 item 6)
tg = []
for DS in C.dataset.unique():
    for g in ["PIEZO1", "TRPV4", "YAP1", "WWTR1"]:
        s = C[(C.dataset == DS) & (C.gene == g) & (C.cell_group == "matrix_remodelling")]
        if not len(s): continue
        npass, nd = int(s.passes_detectability.sum()), len(s)
        tg.append(dict(dataset=DS, target=g, donors_passing=f"{npass}/{nd}",
                       in_scprint_vocabulary=bool(s.in_scprint_vocabulary.iloc[0]),
                       median_detection=round(float(s.detection_fraction.median()), 4),
                       verdict="EVALUABLE" if npass >= np.ceil(nd / 2) else "NOT_EVALUABLE"))
T = pd.DataFrame(tg); T.to_csv(f"{OUT}/p1_target_gate.csv", index=False)
print("\n" + T.to_string(index=False))

json.dump(dict(blockers=blockers,
               vocabulary_size=len(vocab),
               timestamp_utc=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")),
          open(f"{OUT}/p1_coverage_gate.json", "w"), indent=2)
if blockers:
    print("\nBLOCKERS:"); [print("  " + b) for b in blockers]
else:
    print("\nno coverage blocker: every predeclared module meets the 80% rule")
