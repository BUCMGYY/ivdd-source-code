#!/usr/bin/env python3
"""Minimal GPU benchmark for scPRINT on ONE pinned card. Synthetic data only; no IVDD dataset, no
predeclared target. Purpose: confirm the GPU path works and measure runtime, nothing biological."""
import warnings; warnings.simplefilter("ignore")
import os, json, time, inspect, datetime
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np, pandas as pd, anndata as ad, torch
from scipy import sparse
P = "/path/to/user-home/ivdd_pipeline/virtual_cell_integration_20260816"
OUT = f"{P}/results/P1_scprint"
CKPT = f"{P}/environment/checkpoints/official_medium_v1.ckpt"
FORBIDDEN = {"ENSG00000103335", "ENSG00000111199", "ENSG00000137693", "ENSG00000018408"}
SEED = 11
assert torch.cuda.is_available(), "no CUDA device visible"
dev = torch.cuda.get_device_name(0)
print(f"pinned card: {dev} (CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')})", flush=True)

from scprint import scPrint
from scprint.model.flash_attn.flashformer import FlashTransformerEncoder as FTE
ck = torch.load(CKPT, map_location="cpu"); hp = dict(ck["hyper_parameters"]); hp.pop("_instantiator", None)
SIG = set(inspect.signature(scPrint.__init__).parameters) - {"self", "flash_attention_kwargs"}
FSIG = set(inspect.signature(FTE.__init__).parameters) - {"self"}
extra = {k: v for k, v in hp.items() if k not in SIG}; lc = extra.pop("label_counts", None)
kw = {k: v for k, v in hp.items() if k in SIG}; kw["precpt_gene_emb"] = None; kw["transformer"] = "normal"
if lc is not None: kw["classes"] = lc
model = scPrint(**kw, **{k: v for k, v in extra.items() if k in FSIG})
model.load_state_dict(ck["state_dict"], strict=True); model = model.eval()

rng = np.random.default_rng(SEED)
panel = list(rng.choice([g for g in model.genes if g not in FORBIDDEN], size=800, replace=False))
base = rng.gamma(2.0, 1.5, size=800); prog = rng.normal(0, 1, (512, 2)); lo = rng.normal(0, 1, (2, 800))
X = rng.poisson(np.exp(np.log(base)[None] + 0.6 * prog @ lo)).astype(np.float32)
A = ad.AnnData(sparse.csr_matrix(X), obs=pd.DataFrame(index=[f"S{i:05d}" for i in range(512)]),
               var=pd.DataFrame(index=panel))
A.obs["organism_ontology_term_id"] = "NCBITaxon:9606"; A.obs["cell_type"] = "synthetic_cell"
from scdataloader import Preprocessor
App = Preprocessor(do_postp=False, force_preprocess=True, skip_validate=True, min_valid_genes_id=200,
                   min_nnz_genes=10, filter_gene_by_counts=False, filter_cell_by_counts=False,
                   min_dataset_size=64, madoutlier=100, pct_mt_outlier=100, maxdropamount=100)(A.copy())

from scprint.tasks import GNInfer
rows = []
for tag, prec, dt in [("fp32", "32", torch.float32), ("fp16-mixed", "16-mixed", torch.float16)]:
    torch.manual_seed(SEED); np.random.seed(SEED); torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    gn = GNInfer(layer=[0, 1], batch_size=16, num_workers=0, how="most var within", preprocess="softmax",
                 head_agg="mean", filtration="none", forward_mode="none", num_genes=256, max_len=256,
                 precision=prec, dtype=dt, cell_type_col="cell_type", doplot=False, max_cells=256,
                 loc=f"{OUT}/gpu_bench_{tag}_")
    try:
        g = gn(model.cuda(), App.copy(), cell_type="synthetic_cell")
        net = g.varp["GRN"] if hasattr(g, "varp") and "GRN" in g.varp else g.grn.values
        M = np.asarray(net.todense() if sparse.issparse(net) else net, dtype=np.float64)
        rows.append(dict(precision=tag, status="OK", seconds=round(time.time() - t0, 1),
                         shape=str(M.shape), finite=bool(np.isfinite(M).all()),
                         nonzero=int((M != 0).sum()),
                         peak_GPU_MiB=round(torch.cuda.max_memory_allocated() / 2**20, 1)))
    except Exception as e:
        rows.append(dict(precision=tag, status=f"FAILED: {type(e).__name__}: {str(e)[:90]}",
                         seconds=round(time.time() - t0, 1), shape="", finite=False, nonzero=0,
                         peak_GPU_MiB=round(torch.cuda.max_memory_allocated() / 2**20, 1)))
    print(rows[-1], flush=True)
df = pd.DataFrame(rows); df["device"] = dev
df["cuda_visible_devices"] = os.environ.get("CUDA_VISIBLE_DEVICES", "")
df["timestamp_utc"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
df.to_csv(f"{OUT}/scprint_gpu_benchmark.tsv", sep="\t", index=False)
print("GPU_BENCH_DONE")
