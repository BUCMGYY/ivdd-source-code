#!/usr/bin/env python3
"""Task 3 — rebuild GSE165722 (8 NP donors) from deposited counts as a PRIMARY donor-
replicated dataset, per the frozen sc_ANALYSIS_PLAN.md. QC -> scrublet doublets ->
harmony integration -> Leiden. Per-donor QC table + Sample2 QC verdict + fixed-signature
state scoring -> per-donor proportion-in-state (the primary estimand; NO condition test
here — that is Task 5). Ambient-RNA (SoupX/DecontX) needs unfiltered droplets not in the
GEO deposit -> reported as NOT COMPUTABLE (taboo 7)."""
import warnings; warnings.simplefilter("ignore")
import glob,os,numpy as np,pandas as pd,scanpy as sc
import scanpy.external as sce
from scipy import sparse
D="/path/to/user-home/ivdd_pipeline/data/scrna_validation/raw"
OUT="/path/to/user-home/ivdd_pipeline/results"
GRADE={"Sample1":"I","Sample2":"I","Sample3":"II","Sample4":"II","Sample5":"III","Sample6":"III","Sample7":"IV","Sample8":"IV"}
SIG=["COL1A2","COL3A1","CTHRC1","TGFBI","COL5A2","COL6A3","SPARC","FSTL1","ITGB1"]  # fixed (frozen plan)

ads=[]
for f in sorted(glob.glob(f"{D}/*.counts.tsv.gz")):
    s=next((k for k in GRADE if f"_{k}." in os.path.basename(f)),None)
    if not s: continue
    df=pd.read_csv(f,sep="\t",index_col=0)
    a=sc.AnnData(sparse.csr_matrix(df.T.values.astype(np.float32)),
                 obs=pd.DataFrame(index=df.columns),var=pd.DataFrame(index=df.index))
    a.obs["donor"]=s; a.obs["grade"]=GRADE[s]; del df; ads.append(a)
ad=sc.concat(ads,join="inner",index_unique="-"); del ads
ad.var_names_make_unique()
ad.obs["degen"]=ad.obs["grade"].isin(["III","IV"]).map({True:"degenerate",False:"non_degenerate"})
print("raw merged:",ad.shape,flush=True)

# QC metrics
ad.var["mt"]=ad.var_names.str.upper().str.startswith("MT-")
n_mt=int(ad.var["mt"].sum()); print("MT- genes found:",n_mt,flush=True)
sc.pp.calculate_qc_metrics(ad,qc_vars=["mt"],inplace=True,percent_top=None)
# scrublet per donor (doublets)
ad.obs["doublet"]=False; ad.obs["doublet_score"]=np.nan
for s in ad.obs["donor"].unique():
    sub=ad[ad.obs["donor"]==s].copy()
    try:
        sc.pp.scrublet(sub,verbose=False)
        ad.obs.loc[sub.obs_names,"doublet"]=sub.obs["predicted_doublet"].values
        ad.obs.loc[sub.obs_names,"doublet_score"]=sub.obs["doublet_score"].values
    except Exception as e:
        print(f"  scrublet fail {s}: {e}",flush=True)
# apply QC (frozen): 500-7000 genes, <15% mt, drop doublets; genes in >=3 cells
keep=(ad.obs["n_genes_by_counts"]>=500)&(ad.obs["n_genes_by_counts"]<=7000)&(ad.obs["pct_counts_mt"]<15)&(~ad.obs["doublet"])
print(f"QC keep {int(keep.sum())}/{ad.n_obs} cells",flush=True)
adq=ad[keep].copy(); sc.pp.filter_genes(adq,min_cells=3)

# per-donor QC table (BEFORE norm)
rows=[]
for s in sorted(GRADE, key=lambda x:int(x.replace('Sample',''))):
    pre=ad.obs[ad.obs["donor"]==s]; post=adq.obs[adq.obs["donor"]==s]
    rows.append(dict(dataset="GSE165722",donor=s,grade=GRADE[s],
        degen="degenerate" if GRADE[s] in("III","IV") else "non_degenerate",
        n_cells_raw=len(pre),n_cells_qc=len(post),
        median_genes=float(post["n_genes_by_counts"].median()) if len(post) else np.nan,
        median_pct_mt=float(post["pct_counts_mt"].median()) if len(post) else np.nan,
        doublet_rate=float(pre["doublet"].mean()),
        ambient_rna="NOT_COMPUTABLE_no_raw_droplets"))
qc=pd.DataFrame(rows)

# normalize, HVG, PCA, harmony, leiden
sc.pp.normalize_total(adq,target_sum=1e4); sc.pp.log1p(adq); adq.raw=adq
sc.pp.highly_variable_genes(adq,n_top_genes=2000)
adh=adq[:,adq.var.highly_variable].copy(); sc.pp.scale(adh,max_value=10); sc.tl.pca(adh,n_comps=30)
sce.pp.harmony_integrate(adh,"donor")
sc.pp.neighbors(adh,n_neighbors=15,n_pcs=30,use_rep="X_pca_harmony"); sc.tl.leiden(adh,resolution=1.0)
adq.obs["leiden"]=adh.obs["leiden"].values
print("clusters:",adq.obs["leiden"].nunique(),flush=True)

# fixed-signature state score -> in-state = > dataset Q75 (frozen rule)
sig=[g for g in SIG if g in adq.var_names]
sc.tl.score_genes(adq,sig,score_name="state_score")
q75=np.quantile(adq.obs["state_score"],0.75); adq.obs["in_state"]=adq.obs["state_score"]>q75
print(f"signature genes used {len(sig)}/{len(SIG)}; Q75={q75:.3f}",flush=True)

# per-donor primary estimand (proportion in state) + secondary (mean score)
for i,r in qc.iterrows():
    o=adq.obs[adq.obs["donor"]==r["donor"]]
    qc.loc[i,"prop_in_state"]=float(o["in_state"].mean()) if len(o) else np.nan
    qc.loc[i,"mean_state_score"]=float(o["state_score"].mean()) if len(o) else np.nan
qc.to_csv(f"{OUT}/sc_qc_per_donor_GSE165722.csv",index=False)
adq.obs[["donor","grade","degen","leiden","state_score","in_state"]].to_csv(f"{OUT}/sc_cells_GSE165722.csv")
adq.write(f"{OUT}/GSE165722_rebuilt.h5ad")

# Sample2 QC verdict vs frozen thresholds
s2=qc[qc["donor"]=="Sample2"].iloc[0]
fails=[]
if s2["n_cells_qc"]<200: fails.append("n_cells<200")
if s2["median_genes"]<500: fails.append("median_genes<500")
if s2["doublet_rate"]>0.20: fails.append("doublet_rate>20%")
if s2["median_pct_mt"]>15: fails.append("median_mt>15%")
print("\n=== per-donor QC + primary estimand ===")
print(qc[["donor","grade","degen","n_cells_qc","median_genes","median_pct_mt","doublet_rate","prop_in_state","mean_state_score"]].to_string(index=False))
print(f"\n=== Sample2 QC verdict === fails pre-declared QC thresholds: {fails if fails else 'NONE -> retained; report with AND without per taboo 4'}")
print("wrote sc_qc_per_donor_GSE165722.csv, sc_cells_GSE165722.csv, GSE165722_rebuilt.h5ad")
