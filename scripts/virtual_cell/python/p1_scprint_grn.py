#!/usr/bin/env python3
"""P1 step 2 — scPRINT GRN inference on the corrected donor-labelled objects.

Run modes:
  full:<group>          all cells of that group in the dataset
  lodo:<group>:<donor>  leave-one-donor-out
Groups: matrix_remodelling | other_NP  (the frozen state definition is imported, never re-derived)

Only GSE165722 / GSE244889 corrected objects are used; GSE199866 is never opened here.
Cells are never treated as biological replicates: seeds and LODO folds describe stability only.
Edge semantics are read from the API output and never invented — no direction, no activation sign.

Usage: p1_scprint_grn.py <DATASET> <MODE> <SEED>
Output: results/P1_scprint/networks/grn_<tag>.npz  (+ genes.json, meta.json)
"""
import warnings; warnings.simplefilter("ignore")
import os, sys, json, inspect, datetime
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np, pandas as pd, scanpy as sc, anndata as ad, torch
from scipy import sparse

DS, MODE, SEED = sys.argv[1], sys.argv[2], int(sys.argv[3])
P = "/path/to/user-home/ivdd_pipeline/virtual_cell_integration_20260816"
OUT = f"{P}/results/P1_scprint/networks"; os.makedirs(OUT, exist_ok=True)
CKPT = f"{P}/environment/checkpoints/official_medium_v1.ckpt"
TAG = f"{DS}_{MODE.replace(':','-')}_seed{SEED}"
N_GENES = int(os.environ.get("P1_N_GENES", "512"))     # scored gene space per network
MAX_CELLS = int(os.environ.get("P1_MAX_CELLS", "512"))
torch.set_num_threads(4)
def log(m): print(f"[{datetime.datetime.now(datetime.timezone.utc):%H:%M:%S}] {m}", flush=True)

# ---------------------------------------------------------------- cells
A = sc.read_h5ad(f"{P}/results/P0_audit/{DS}_corrected_counts.h5ad")
state = A.obs["matrix_remodelling_state"].astype(bool).values
donors = A.obs["donor"].astype(str).values
parts = MODE.split(":")
grp = parts[1]
mask = state if grp == "matrix_remodelling" else ~state
dropped = ""
if parts[0] == "lodo":
    dropped = parts[2]; mask = mask & (donors != dropped)
log(f"{DS} | {MODE} | seed {SEED}: {int(mask.sum())} cells, "
    f"{len(set(donors[mask]))} donors" + (f", dropped {dropped}" if dropped else ""))
if mask.sum() < 100:
    json.dump(dict(status="NOT_EVALUABLE", reason=f"only {int(mask.sum())} cells"),
              open(f"{OUT}/meta_{TAG}.json", "w"), indent=2)
    sys.exit(f"NOT_EVALUABLE: {int(mask.sum())} cells")

S = A[mask].copy()

# ---------------------------------------------------------------- gene space (frozen rule)
# predeclared module genes are ALWAYS scored; the rest of the space is filled with the most variable
# genes, chosen deterministically. This is fixed before any network is inspected.
MOD = pd.read_csv(f"{P}/preregistration/PREDECLARED_GENE_SETS.csv")
module_genes = sorted(set(MOD.gene) & set(S.var_names))
S2E = pd.read_csv(f"{P}/results/P2_virtual_real_benchmark/human_symbol_to_ensembl_bionty.csv").dropna()
nn = S2E.groupby("symbol").ensembl_gene_id.nunique()
S2E = dict(zip(*S2E[S2E.symbol.isin(nn[nn == 1].index)][["symbol", "ensembl_gene_id"]].values.T))
vocab = set(json.load(open(f"{P}/results/P1_scprint/scprint_vocabulary.json")))

Xc = sparse.csr_matrix(S.layers["counts"])
det = np.asarray((Xc > 0).sum(0)).ravel() / S.n_obs
mean_expr = np.asarray(sparse.csr_matrix(S.X).mean(0)).ravel()
var_expr = np.asarray(sparse.csr_matrix(S.X.power(2)).mean(0)).ravel() - mean_expr ** 2
ok = np.array([(g in S2E) and (S2E[g] in vocab) for g in S.var_names])
order = np.argsort(-np.where(ok, var_expr, -np.inf))
filler = [S.var_names[i] for i in order if S.var_names[i] not in set(module_genes)][:max(0, N_GENES - len(module_genes))]
panel = sorted(set(module_genes) | set(filler))
panel = [g for g in panel if g in S2E and S2E[g] in vocab]
log(f"  scored gene space: {len(panel)} genes ({len(set(panel)&set(module_genes))} predeclared)")

sub = S[:, panel].copy()
sub.var["ensembl_id"] = [S2E[g] for g in panel]
sub.var_names = [S2E[g] for g in panel]              # scPRINT keys on Ensembl IDs
sub.X = sparse.csr_matrix(sub.layers["counts"])      # raw counts in X for the model
sub.obs["organism_ontology_term_id"] = "NCBITaxon:9606"
sub.obs["cell_type"] = "NP_cell"
rng = np.random.default_rng(SEED)
if sub.n_obs > MAX_CELLS:
    sub = sub[rng.choice(sub.n_obs, MAX_CELLS, replace=False)].copy()
log(f"  cells passed to scPRINT: {sub.n_obs}")

# ---------------------------------------------------------------- model
from scprint import scPrint
from scprint.model.flash_attn.flashformer import FlashTransformerEncoder as FTE
ck = torch.load(CKPT, map_location="cpu"); hp = dict(ck["hyper_parameters"]); hp.pop("_instantiator", None)
SIG = set(inspect.signature(scPrint.__init__).parameters) - {"self", "flash_attention_kwargs"}
FSIG = set(inspect.signature(FTE.__init__).parameters) - {"self"}
extra = {k: v for k, v in hp.items() if k not in SIG}; lc = extra.pop("label_counts", None)
kw = {k: v for k, v in hp.items() if k in SIG}; kw["precpt_gene_emb"] = None; kw["transformer"] = "normal"
if lc is not None: kw["classes"] = lc
model = scPrint(**kw, **{k: v for k, v in extra.items() if k in FSIG})
model.load_state_dict(ck["state_dict"], strict=True)      # strict: no silent architecture drift
model = model.eval()
use_gpu = torch.cuda.is_available()
if use_gpu: model = model.cuda()
log(f"  model loaded (strict=True), device={'cuda' if use_gpu else 'cpu'}")

from scdataloader import Preprocessor
pp = Preprocessor(do_postp=False, force_preprocess=True, skip_validate=True,
                  min_valid_genes_id=min(200, len(panel) // 2), min_nnz_genes=10,
                  filter_gene_by_counts=False, filter_cell_by_counts=False,
                  min_dataset_size=64, madoutlier=100, pct_mt_outlier=100, maxdropamount=100)
sub = pp(sub)
log(f"  preprocessed: {sub.shape}")

from scprint.tasks import GNInfer
torch.manual_seed(SEED); np.random.seed(SEED)
gn = GNInfer(layer=[0, 1], batch_size=16, num_workers=0, how="most var within", preprocess="softmax",
             head_agg="mean", filtration="none", forward_mode="none",
             num_genes=len(panel), max_len=len(panel),
             precision="32", dtype=torch.float32, cell_type_col="cell_type",
             doplot=False, max_cells=MAX_CELLS, loc=f"{OUT}/tmp_{TAG}_")
g = gn(model, sub, cell_type="NP_cell")
net = g.varp["GRN"] if hasattr(g, "varp") and "GRN" in g.varp else (g.grn.values if hasattr(g, "grn") else g)
M = np.asarray(net.todense() if sparse.issparse(net) else net, dtype=np.float32)
gene_ids = list(g.var_names) if hasattr(g, "var_names") else [S2E[x] for x in panel]
E2S = {v: k for k, v in S2E.items()}
symbols = [E2S.get(e, e) for e in gene_ids]
log(f"  network {M.shape}, finite={np.isfinite(M).all()}, nonzero={int((M!=0).sum())}")

np.savez_compressed(f"{OUT}/grn_{TAG}.npz", network=M, genes=np.array(gene_ids), symbols=np.array(symbols))
json.dump(dict(status="OK", dataset=DS, mode=MODE, group=grp, dropped_donor=dropped, seed=SEED,
               n_cells_input=int(mask.sum()), n_cells_scored=int(sub.n_obs),
               n_donors=len(set(donors[mask])), donors=sorted(set(donors[mask].tolist())),
               n_genes=int(M.shape[0]), n_predeclared_in_space=len(set(panel) & set(module_genes)),
               finite=bool(np.isfinite(M).all()), symmetric=bool(np.allclose(M, M.T)),
               device="cuda" if use_gpu else "cpu",
               edge_semantics="as emitted by GNInfer; no direction or activation sign is invented",
               timestamp_utc=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")),
          open(f"{OUT}/meta_{TAG}.json", "w"), indent=2)
print(f"P1_GRN_DONE {TAG}")
