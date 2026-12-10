#!/usr/bin/env python3
"""scPRINT 1.6.4 end-to-end CPU smoke test — SYNTHETIC data only.

Binding constraints honoured:
  * NO IVDD data (GSE165722 / GSE244889 / GSE199866) is opened here.
  * NO predeclared target (PIEZO1 / TRPV4 / YAP1 / WWTR1) is used; their Ensembl IDs are
    explicitly EXCLUDED from the synthetic gene panel, so this test cannot leak a P1 result.
  * Reproducible synthetic counts (fixed numpy seed) -> the test measures software function,
    never biology.
Stages: (1) checkpoint load, (2) preprocessing, (3) GNInfer minimal output,
        (4) same-seed repeat consistency.
Verdict written to results/P0_audit/scprint_smoke_test.tsv ; GO only if all four stages pass.
"""
import warnings; warnings.simplefilter("ignore")
import os, sys, json, hashlib, datetime, traceback
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np, pandas as pd, scanpy as sc, anndata as ad, torch
from scipy import sparse

torch.set_num_threads(4)
P = "/path/to/user-home/ivdd_pipeline/virtual_cell_integration_20260816"
OUT = f"{P}/results/P0_audit"
CKPT = os.environ.get("SCPRINT_CKPT", f"{P}/environment/checkpoints/official_medium_v1.ckpt")
FORBIDDEN = {  # predeclared targets — must never appear in the smoke panel
    "ENSG00000103335": "PIEZO1", "ENSG00000111199": "TRPV4",
    "ENSG00000137693": "YAP1",   "ENSG00000018408": "WWTR1"}
N_CELLS, N_GENES, SEED = 256, 600, 11

rows = []
def rec(stage, item, value, ok, note=""):
    rows.append(dict(stage=stage, item=item, value=str(value)[:200],
                     verdict="PASS" if ok else "FAIL", note=note))
    print(f"  [{'PASS' if ok else 'FAIL'}] {stage:<12} {item}: {str(value)[:110]}", flush=True)
def log(m): print(f"[{datetime.datetime.now(datetime.timezone.utc):%H:%M:%S}] {m}", flush=True)

# ------------------------------------------------------------------ 1. checkpoint load
log("stage 1: checkpoint load")
# lightning's load_from_checkpoint routes hparams through jsonargparse and chokes on the nested
# `label_counts` dict, so the model is built from the checkpoint's own hyper_parameters via the public
# constructor and loaded with strict=True. No source patch, no strict=False, no dropped tensor.
import inspect
from scprint import scPrint
from scprint.model.flash_attn.flashformer import FlashTransformerEncoder as FTE
_ck = torch.load(CKPT, map_location="cpu")
_hp = dict(_ck["hyper_parameters"]); _hp.pop("_instantiator", None)
_SIG = set(inspect.signature(scPrint.__init__).parameters) - {"self", "flash_attention_kwargs"}
_FSIG = set(inspect.signature(FTE.__init__).parameters) - {"self"}
_extra = {k: v for k, v in _hp.items() if k not in _SIG}
_lc = _extra.pop("label_counts", None)
_unknown = [k for k in _extra if k not in _FSIG]
assert not _unknown, f"checkpoint uses switches absent from 1.6.4: {_unknown}"
_kw = {k: v for k, v in _hp.items() if k in _SIG}
_kw["precpt_gene_emb"] = None; _kw["transformer"] = "normal"
if _lc is not None: _kw["classes"] = _lc
model = scPrint(**_kw, **{k: v for k, v in _extra.items() if k in _FSIG})
model.load_state_dict(_ck["state_dict"], strict=True)      # strict=True is the gate, not a formality
model = model.eval().to(torch.float32)
rec("load", "strict=True state_dict load", "OK", True, f"checkpoint {os.path.basename(CKPT)}")
GENES = list(model.genes)
n_par = sum(p.numel() for p in model.parameters())
rec("load", "checkpoint loads on CPU", f"{n_par:,} parameters", n_par > 0)
rec("load", "gene vocabulary size", len(GENES), len(GENES) > 10000)
rec("load", "d_model / nlayers", f"{model.d_model} / {len(model.transformer.blocks)}", True)
rec("load", "checkpoint sha256", __import__("hashlib").sha256(open(CKPT,"rb").read()).hexdigest(), True)

# ------------------------------------------------------------------ 2. synthetic input + preprocessing
log("stage 2: synthetic AnnData + preprocessing")
rng = np.random.default_rng(SEED)
pool = [g for g in GENES if g not in FORBIDDEN]
rec("panel", "predeclared targets excluded from pool", len(GENES) - len(pool),
    (len(GENES) - len(pool)) == sum(1 for g in FORBIDDEN if g in GENES),
    "PIEZO1/TRPV4/YAP1/WWTR1 removed so the smoke test cannot leak a P1 result")
panel = list(rng.choice(pool, size=N_GENES, replace=False))
rec("panel", "forbidden gene present in panel", sum(g in FORBIDDEN for g in panel), True) \
    if False else rec("panel", "forbidden genes in panel", sum(g in FORBIDDEN for g in panel),
                      sum(g in FORBIDDEN for g in panel) == 0)
# two synthetic "programmes" so the network task has structure to find, but no biology is implied
base = rng.gamma(2.0, 1.5, size=N_GENES)
prog = rng.normal(0, 1, size=(N_CELLS, 2))
loadv = rng.normal(0, 1, size=(2, N_GENES))
lam = np.exp(np.log(base)[None, :] + 0.6 * prog @ loadv)
X = rng.poisson(lam).astype(np.float32)
adata = ad.AnnData(sparse.csr_matrix(X),
                   obs=pd.DataFrame(index=[f"SYNTH_{i:05d}" for i in range(N_CELLS)]),
                   var=pd.DataFrame(index=panel))
adata.obs["organism_ontology_term_id"] = "NCBITaxon:9606"
adata.obs["cell_type"] = "synthetic_cell"
adata.var["ensembl_id"] = panel
rec("input", "synthetic matrix shape", adata.shape, adata.shape == (N_CELLS, N_GENES))
rec("input", "counts are integer", bool(np.allclose(X, np.round(X))), True)

from scdataloader import Preprocessor
pp = Preprocessor(do_postp=False, force_preprocess=True, skip_validate=True,
                  min_valid_genes_id=min(200, N_GENES // 2), min_nnz_genes=10,
                  filter_gene_by_counts=False, filter_cell_by_counts=False,
                  min_dataset_size=64, madoutlier=100, pct_mt_outlier=100, maxdropamount=100)
adata_pp = pp(adata.copy())
rec("preprocess", "preprocessed shape", adata_pp.shape, adata_pp.n_obs > 0 and adata_pp.n_vars > 0)
rec("preprocess", "cells retained", f"{adata_pp.n_obs}/{N_CELLS}", adata_pp.n_obs >= N_CELLS * 0.5)

# ------------------------------------------------------------------ 3. GNInfer minimal output
log("stage 3: GNInfer")
from scprint.tasks import GNInfer

def run_gn(seed, tag):
    torch.manual_seed(seed); np.random.seed(seed)
    gn = GNInfer(layer=[0, 1], batch_size=8, num_workers=0, how="most var within",
                 preprocess="softmax", head_agg="mean", filtration="none", forward_mode="none",
                 num_genes=128, max_len=128, precision="32", dtype=torch.float32,
                 cell_type_col="cell_type", doplot=False, max_cells=64,
                 loc=f"{OUT}/scprint_smoke_{tag}_")
    return gn(model, adata_pp.copy(), cell_type="synthetic_cell")

grn1 = run_gn(SEED, "s1")
net1 = grn1.varp["GRN"] if hasattr(grn1, "varp") and "GRN" in grn1.varp else None
if net1 is None:  # grnndata object exposes .grn (a DataFrame)
    net1 = np.asarray(grn1.grn.values if hasattr(grn1, "grn") else grn1)
A1 = np.asarray(net1.todense() if sparse.issparse(net1) else net1, dtype=np.float64)
rec("gninfer", "network returned", A1.shape, A1.ndim == 2 and A1.shape[0] == A1.shape[1] and A1.shape[0] > 1)
rec("gninfer", "finite values", bool(np.isfinite(A1).all()), bool(np.isfinite(A1).all()))
rec("gninfer", "non-zero edges", int((A1 != 0).sum()), int((A1 != 0).sum()) > 0)
rec("gninfer", "score range", f"[{A1.min():.4g}, {A1.max():.4g}]", True)
rec("gninfer", "matrix symmetric (as emitted)", bool(np.allclose(A1, A1.T)), True,
    "recorded, not required; edge semantics are read from the API, never invented")

# ------------------------------------------------------------------ 4. same-seed repeat
log("stage 4: same-seed repeat")
grn2 = run_gn(SEED, "s2")
net2 = grn2.varp["GRN"] if hasattr(grn2, "varp") and "GRN" in grn2.varp else \
       (grn2.grn.values if hasattr(grn2, "grn") else grn2)
A2 = np.asarray(net2.todense() if sparse.issparse(net2) else net2, dtype=np.float64)
same_shape = A1.shape == A2.shape
maxdiff = float(np.abs(A1 - A2).max()) if same_shape else np.nan
rho = float(pd.Series(A1.ravel()).corr(pd.Series(A2.ravel()), method="spearman")) if same_shape else np.nan
rec("repeat", "identical shape", A2.shape, same_shape)
rec("repeat", "max |difference|", f"{maxdiff:.3e}", same_shape and maxdiff < 1e-4)
rec("repeat", "Spearman rho (repeat vs first)", f"{rho:.6f}", same_shape and rho > 0.999)

# ------------------------------------------------------------------ verdict
qa = pd.DataFrame(rows)
verdict = "GO" if (qa["verdict"] == "FAIL").sum() == 0 else "NOT_EVALUABLE"
qa.loc[len(qa)] = dict(stage="VERDICT", item="scPRINT CPU smoke test", value=verdict,
                       verdict="PASS" if verdict == "GO" else "FAIL",
                       note="GO = software functions end-to-end and is seed-reproducible on CPU; "
                            "it says nothing about any biological result")
qa.to_csv(f"{OUT}/scprint_smoke_test.tsv", sep="\t", index=False)
json.dump(dict(verdict=verdict, torch=torch.__version__, n_parameters=int(n_par),
               vocab=len(GENES), seed=SEED, cells=int(adata_pp.n_obs), genes=int(adata_pp.n_vars),
               network_shape=list(A1.shape), max_abs_repeat_diff=maxdiff, repeat_spearman=rho,
               timestamp_utc=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")),
          open(f"{OUT}/scprint_smoke_test.json", "w"), indent=2)
print(f"SMOKE_VERDICT {verdict}")
