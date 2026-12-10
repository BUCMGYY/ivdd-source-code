#!/usr/bin/env python3
"""Task 3/4 — ingest GSE244889 (7 scRNA NP donors, 10x) with the SAME pipeline as
GSE165722 (frozen plan): QC -> scrublet -> harmony -> Leiden; fixed-signature state
score -> per-donor proportion-in-state. Degenerate=grade 3/4 (SDD), non=grade 1/2 (MDD).
(6 further GSE244889 samples are bulk RNA-seq -> excluded, see inventory.)"""
import warnings; warnings.simplefilter("ignore")
import os,numpy as np,pandas as pd,scanpy as sc
import scanpy.external as sce
TENX="/path/to/user-home/ivdd_pipeline/data/scrna_GSE244889/tenx"
OUT="/path/to/user-home/ivdd_pipeline/results"
GRADE={"Pa-17F":1,"Pb-55F":1,"Pab-24M":2,"Pab-30M":2,"Pc-41M":3,"Pd-62F":4,"Pd-59F":4}
SIG=["COL1A2","COL3A1","CTHRC1","TGFBI","COL5A2","COL6A3","SPARC","FSTL1","ITGB1"]  # fixed

ads=[]
for s,g in GRADE.items():
    a=sc.read_10x_mtx(f"{TENX}/{s}",var_names="gene_symbols",cache=False)
    a.var_names_make_unique(); a.obs["donor"]=s; a.obs["grade"]=g; ads.append(a)
    print(f"  {s} g{g}: {a.shape}",flush=True)
ad=sc.concat(ads,join="inner",index_unique="-"); del ads; ad.var_names_make_unique()
ad.obs["degen"]=ad.obs["grade"].isin([3,4]).map({True:"degenerate",False:"non_degenerate"})
print("raw merged:",ad.shape,flush=True)

ad.var["mt"]=ad.var_names.str.upper().str.startswith("MT-")
print("MT- genes:",int(ad.var["mt"].sum()),flush=True)
sc.pp.calculate_qc_metrics(ad,qc_vars=["mt"],inplace=True,percent_top=None)
ad.obs["doublet"]=False
for s in ad.obs["donor"].unique():
    sub=ad[ad.obs["donor"]==s].copy()
    try:
        sc.pp.scrublet(sub,verbose=False)
        ad.obs.loc[sub.obs_names,"doublet"]=sub.obs["predicted_doublet"].values
    except Exception as e: print(f"  scrublet fail {s}: {e}",flush=True)
keep=(ad.obs["n_genes_by_counts"]>=500)&(ad.obs["n_genes_by_counts"]<=7000)&(ad.obs["pct_counts_mt"]<15)&(~ad.obs["doublet"])
print(f"QC keep {int(keep.sum())}/{ad.n_obs}",flush=True)
adq=ad[keep].copy(); sc.pp.filter_genes(adq,min_cells=3)

rows=[]
for s,g in GRADE.items():
    pre=ad.obs[ad.obs["donor"]==s]; post=adq.obs[adq.obs["donor"]==s]
    rows.append(dict(dataset="GSE244889",donor=s,grade=g,
        degen="degenerate" if g in(3,4) else "non_degenerate",
        n_cells_raw=len(pre),n_cells_qc=len(post),
        median_genes=float(post["n_genes_by_counts"].median()) if len(post) else np.nan,
        median_pct_mt=float(post["pct_counts_mt"].median()) if len(post) else np.nan,
        doublet_rate=float(pre["doublet"].mean()),
        ambient_rna="NOT_COMPUTABLE_no_raw_droplets"))
qc=pd.DataFrame(rows)

sc.pp.normalize_total(adq,target_sum=1e4); sc.pp.log1p(adq); adq.raw=adq
sc.pp.highly_variable_genes(adq,n_top_genes=2000)
adh=adq[:,adq.var.highly_variable].copy(); sc.pp.scale(adh,max_value=10); sc.tl.pca(adh,n_comps=30)
sce.pp.harmony_integrate(adh,"donor")
sc.pp.neighbors(adh,n_neighbors=15,n_pcs=30,use_rep="X_pca_harmony"); sc.tl.leiden(adh,resolution=1.0)
adq.obs["leiden"]=adh.obs["leiden"].values
sig=[g for g in SIG if g in adq.var_names]
sc.tl.score_genes(adq,sig,score_name="state_score")
q75=np.quantile(adq.obs["state_score"],0.75); adq.obs["in_state"]=adq.obs["state_score"]>q75
print(f"signature {len(sig)}/{len(SIG)}; Q75={q75:.3f}; clusters={adq.obs['leiden'].nunique()}",flush=True)
for i,r in qc.iterrows():
    o=adq.obs[adq.obs["donor"]==r["donor"]]
    qc.loc[i,"prop_in_state"]=float(o["in_state"].mean()) if len(o) else np.nan
    qc.loc[i,"mean_state_score"]=float(o["state_score"].mean()) if len(o) else np.nan
qc.to_csv(f"{OUT}/sc_qc_per_donor_GSE244889.csv",index=False)
adq.obs[["donor","grade","degen","leiden","state_score","in_state"]].to_csv(f"{OUT}/sc_cells_GSE244889.csv")
adq.write(f"{OUT}/GSE244889_rebuilt.h5ad")
print("\n=== GSE244889 per-donor ===")
print(qc[["donor","grade","degen","n_cells_qc","median_genes","median_pct_mt","doublet_rate","prop_in_state","mean_state_score"]].to_string(index=False))
print("wrote sc_qc_per_donor_GSE244889.csv, GSE244889_rebuilt.h5ad")
