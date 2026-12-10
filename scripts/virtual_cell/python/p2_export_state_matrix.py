#!/usr/bin/env python3
"""Export the frozen matrix-remodelling NP-state raw-count submatrix for scTenifoldKnk.
Stays sparse; writes MatrixMarket + gene/cell/donor lists so the R side never touches the h5ad."""
import warnings; warnings.simplefilter("ignore")
import sys, os, numpy as np, scanpy as sc
from scipy import sparse, io as sio
DS = sys.argv[1]
P = "/path/to/user-home/ivdd_pipeline/virtual_cell_integration_20260816"
OUT = f"{P}/results/P2_virtual_real_benchmark/sctenifold_rerun/{DS}_input"
os.makedirs(OUT, exist_ok=True)
A = sc.read_h5ad(f"{P}/results/P0_audit/{DS}_corrected_counts.h5ad")
ins = A.obs["matrix_remodelling_state"].astype(bool).values
S = A[ins]
X = sparse.csr_matrix(S.layers["counts"])          # cells x genes, raw counts
keep_g = np.asarray((X > 0).sum(0)).ravel() >= 10  # gene detected in >=10 state cells
lib = np.asarray(X.sum(1)).ravel()
keep_c = lib >= 1000
X = X[keep_c][:, keep_g]
genes = S.var_names[keep_g]; cells = S.obs_names[keep_c]; donors = S.obs["donor"].values[keep_c]
sio.mmwrite(f"{OUT}/counts.mtx", X.T.tocoo())      # genes x cells for scTenifoldKnk
open(f"{OUT}/genes.txt", "w").write("\n".join(map(str, genes)))
open(f"{OUT}/cells.txt", "w").write("\n".join(map(str, cells)))
open(f"{OUT}/donors.txt", "w").write("\n".join(map(str, donors)))
print(f"{DS}: state cells {int(ins.sum())} -> after QC {X.shape[0]} cells x {X.shape[1]} genes, "
      f"donors {len(set(donors))}")
for t in ["TRPV4", "PIEZO1", "YAP1", "WWTR1"]:
    if t in set(genes):
        i = list(genes).index(t)
        print(f"  {t}: detected in {int((X[:, i] > 0).sum())}/{X.shape[0]} state cells")
    else:
        print(f"  {t}: ABSENT after QC")
