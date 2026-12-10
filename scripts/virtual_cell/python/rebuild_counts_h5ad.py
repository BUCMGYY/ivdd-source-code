#!/usr/bin/env python3
"""Rebuild GSE165722 / GSE244889 donor-labelled objects PRESERVING TRUE RAW COUNTS.

Why: the existing *_rebuilt.h5ad store log-normalised values in BOTH X and .raw (the old scripts ran
`normalize_total -> log1p -> adq.raw = adq`), so no raw-count layer survived.

Design rules honoured here
  * PRIMARY cell selection = strict reproduction of the frozen canonical QC whitelist
    (`results/sc_cells_<DS>.csv`). Scrublet is re-run only as a REPRODUCIBILITY QA and never used to
    select cells for the primary object; any discrepancy is reported, not silently substituted.
  * matching key is dataset + donor + ORIGINAL barcode (raw barcodes repeat across donors:
    GSE165722 6825/25820 unique, GSE244889 51339/51649 unique -> barcode-only matching would misassign).
  * canonical object: X = log-normalised, layers["counts"] = raw counts (sparse, never rounded unless
    the input is verified integer UMI)
  * a separate *_scprint_input.h5ad with X = raw counts, recording the canonical SHA256 in .uns
  * the matrix-remodelling state is IMPORTED, never re-derived
  * everything stays sparse; no toarray()/todense() on a full matrix
Usage: rebuild_counts_h5ad.py <GSE165722|GSE244889>
"""
import warnings; warnings.simplefilter("ignore")
import sys, os, glob, hashlib, datetime
import numpy as np, pandas as pd, scanpy as sc, anndata as ad
from scipy import sparse

DS = sys.argv[1]
IV = "/path/to/user-home/ivdd_pipeline"
P  = f"{IV}/virtual_cell_integration_20260816"
OUT= f"{P}/results/P0_audit"
os.makedirs(OUT, exist_ok=True)
sc.settings.n_jobs = 4
SCRUBLET_SEED = 0                      # scanpy default; recorded explicitly

CFG = {
 "GSE165722": dict(src=f"{IV}/data/scrna_validation/raw/*.counts.tsv.gz", kind="tsv",
    grade={"Sample1":"I","Sample2":"I","Sample3":"II","Sample4":"II",
           "Sample5":"III","Sample6":"III","Sample7":"IV","Sample8":"IV"},
    degen=lambda g: "degenerate" if g in ("III","IV") else "non_degenerate",
    canonical=f"{IV}/results/GSE165722_rebuilt.h5ad",
    whitelist=f"{IV}/results/sc_cells_GSE165722.csv",
    qc_ref=f"{IV}/results/sc_qc_per_donor_GSE165722.csv"),
 "GSE244889": dict(src=f"{IV}/data/scrna_GSE244889/tenx", kind="tenx",
    grade={"Pa-17F":1,"Pb-55F":1,"Pab-24M":2,"Pab-30M":2,"Pc-41M":3,"Pd-62F":4,"Pd-59F":4},
    degen=lambda g: "degenerate" if int(g)>=3 else "non_degenerate",
    canonical=f"{IV}/results/GSE244889_rebuilt.h5ad",
    whitelist=f"{IV}/results/sc_cells_GSE244889.csv",
    qc_ref=f"{IV}/results/sc_qc_per_donor_GSE244889.csv"),
}[DS]

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda: f.read(1<<20), b''): h.update(b)
    return h.hexdigest()
def sha_set(s):
    return hashlib.sha256("\n".join(sorted(s)).encode()).hexdigest()
def log(m): print(f"[{datetime.datetime.now(datetime.timezone.utc):%H:%M:%S}] {m}", flush=True)

qa=[]
def add(cat,item,value,expected,ok,note=""):
    qa.append(dict(dataset=DS,category=cat,item=item,value=str(value),expected=str(expected),
                   verdict="PASS" if ok else "FAIL",note=note))

# ---------------------------------------------------------------- 1. RAW counts, per donor
log(f"loading raw counts for {DS}")
src_records=[]; ads=[]; dup_rows=[]
if CFG["kind"]=="tsv":
    for f in sorted(glob.glob(CFG["src"])):
        s=next((k for k in CFG["grade"] if f"_{k}." in os.path.basename(f)), None)
        if not s: continue
        df=pd.read_csv(f, sep="\t", index_col=0)
        X=sparse.csr_matrix(df.T.values.astype(np.float32))
        a=ad.AnnData(X, obs=pd.DataFrame(index=df.columns), var=pd.DataFrame(index=df.index))
        a.obs["donor"]=s; a.obs["original_sample"]=os.path.basename(f).split("_")[0]
        a.obs["orig_barcode"]=a.obs_names
        src_records.append(dict(donor=s, source_file=f, bytes=os.path.getsize(f), sha256=sha(f),
            mtime_utc=datetime.datetime.utcfromtimestamp(os.path.getmtime(f)).strftime("%Y-%m-%dT%H:%M:%SZ"),
            cells=a.n_obs, genes=a.n_vars, total_umi=float(X.sum()), nonzero=int(X.nnz)))
        del df; ads.append(a); log(f"  {s}: {a.shape}")
else:
    for s in CFG["grade"]:
        d=f"{CFG['src']}/{s}"
        a=sc.read_10x_mtx(d, var_names="gene_symbols", cache=False)
        a.X=sparse.csr_matrix(a.X); a.obs["donor"]=s; a.obs["original_sample"]=s
        a.obs["orig_barcode"]=a.obs_names
        mtx=glob.glob(f"{d}/matrix.mtx*")[0]
        src_records.append(dict(donor=s, source_file=mtx, bytes=os.path.getsize(mtx), sha256=sha(mtx),
            mtime_utc=datetime.datetime.utcfromtimestamp(os.path.getmtime(mtx)).strftime("%Y-%m-%dT%H:%M:%SZ"),
            cells=a.n_obs, genes=a.n_vars, total_umi=float(a.X.sum()), nonzero=int(a.X.nnz)))
        ads.append(a); log(f"  {s}: {a.shape}")
for a in ads:
    vc=pd.Series(a.var_names).value_counts()
    for g,n in vc[vc>1].items():
        dup_rows.append(dict(dataset=DS, donor=str(a.obs["donor"][0]), symbol=g, n_occurrences=int(n),
            resolution="var_names_make_unique suffixes; suffixed copies are NOT treated as distinct "
                       "biological genes and are excluded from predeclared-gene matching"))
    a.var_names_make_unique()
A = sc.concat(ads, join="inner", index_unique="-"); del ads
A.var_names_make_unique()
A.obs["grade"]=A.obs["donor"].map(CFG["grade"]).astype(str)
A.obs["degen"]=A.obs["grade"].map(CFG["degen"])
A.obs["dataset"]=DS
A.obs["match_key"]=A.obs["dataset"].astype(str)+"|"+A.obs["donor"].astype(str)+"|"+A.obs["orig_barcode"].astype(str)
RAW_SHAPE=A.shape; RAW_TOTAL=float(A.X.sum())
log(f"merged raw: {A.shape}, total UMI {RAW_TOTAL:.0f}, nnz {A.X.nnz}")

# integer-UMI verification BEFORE any decision about rounding
dat=A.X.data
is_int=bool(np.allclose(dat, np.round(dat)))
add("counts","input is integer UMI (no rounding applied)",is_int,True,is_int,
    "counts are stored exactly as deposited; round() is never applied")

# ---------------------------------------------------------------- 2. QC metrics + Scrublet (QA only)
A.var["mt"]=A.var_names.str.upper().str.startswith("MT-")
sc.pp.calculate_qc_metrics(A, qc_vars=["mt"], inplace=True, percent_top=None)
import skimage, scipy
try:
    import scrublet as scr_mod; SCRUBLET_VER=getattr(scr_mod,"__version__","unknown")
except ModuleNotFoundError:
    SCRUBLET_VER=f"scanpy-bundled (sc.pp.scrublet, scanpy {sc.__version__}); no standalone scrublet package" 
scrub_rows=[]
A.obs["scrublet_doublet"]=False; A.obs["scrublet_score"]=np.nan
for s in A.obs["donor"].unique():
    sub=A[A.obs["donor"]==s].copy()
    try:
        sc.pp.scrublet(sub, random_state=SCRUBLET_SEED, verbose=False)
        A.obs.loc[sub.obs_names,"scrublet_doublet"]=sub.obs["predicted_doublet"].values
        A.obs.loc[sub.obs_names,"scrublet_score"]=sub.obs["doublet_score"].values
        thr=sub.uns.get("scrublet",{}).get("threshold",np.nan)
        scrub_rows.append(dict(dataset=DS,donor=s,n_cells=sub.n_obs,
            n_predicted_doublets=int(sub.obs["predicted_doublet"].sum()),
            doublet_rate=float(sub.obs["predicted_doublet"].mean()),
            score_threshold=float(thr) if thr==thr else np.nan,
            random_state=SCRUBLET_SEED, expected_doublet_rate=0.05,
            sim_doublet_ratio=2.0, min_counts=3, min_cells=3, min_gene_variability_pctl=85,
            n_prin_comps=30, status="OK"))
    except Exception as e:
        scrub_rows.append(dict(dataset=DS,donor=s,n_cells=sub.n_obs,n_predicted_doublets=np.nan,
            doublet_rate=np.nan,score_threshold=np.nan,random_state=SCRUBLET_SEED,
            expected_doublet_rate=0.05,sim_doublet_ratio=2.0,min_counts=3,min_cells=3,
            min_gene_variability_pctl=85,n_prin_comps=30,status=f"FAILED: {str(e)[:60]}"))
        log(f"  scrublet fail {s}: {str(e)[:60]}")
SCR=pd.DataFrame(scrub_rows)
SCR["scrublet_version"]=SCRUBLET_VER
SCR["skimage_version"]=skimage.__version__; SCR["numpy_version"]=np.__version__
SCR["scipy_version"]=scipy.__version__; SCR["scanpy_version"]=sc.__version__
SCR.to_csv(f"{OUT}/scrublet_qa_{DS}.tsv",sep="\t",index=False)
log(f"scrublet QA: {(SCR.status=='OK').sum()}/{len(SCR)} donors OK")

# ---------------------------------------------------------------- 3. PRIMARY selection = frozen whitelist
WL=pd.read_csv(CFG["whitelist"], index_col=0)
wl_sha=sha(CFG["whitelist"])
# rebuild the frozen match key: frozen index is "<orig_barcode>-<concat_idx>"; donor column is present
wl=WL.copy()
wl["orig_barcode"]=pd.Series(wl.index).str.rsplit("-",n=1).str[0].values
wl["match_key"]=DS+"|"+wl["donor"].astype(str)+"|"+wl["orig_barcode"].astype(str)
add("whitelist","frozen whitelist duplicated match_key",int(wl["match_key"].duplicated().sum()),0,
    wl["match_key"].duplicated().sum()==0)
keymap=pd.Index(A.obs["match_key"])
sel=keymap.isin(set(wl["match_key"]))
log(f"whitelist match: {int(sel.sum())}/{len(wl)} frozen cells found in the rebuilt raw object")
Q=A[sel].copy()
# order-independent QA of the two barcode sets
new_keys=set(Q.obs["match_key"]); frz_keys=set(wl["match_key"])
inter=new_keys & frz_keys; new_only=new_keys-frz_keys; frz_only=frz_keys-new_keys
jac=len(inter)/len(new_keys|frz_keys) if (new_keys|frz_keys) else np.nan
add("concordance","cells matched (intersection)",len(inter),len(frz_keys),len(inter)==len(frz_keys))
add("concordance","new-only cells",len(new_only),0,len(new_only)==0)
add("concordance","frozen-only cells (not recovered)",len(frz_only),0,len(frz_only)==0)
add("concordance","Jaccard(new, frozen)",f"{jac:.6f}",1.0,abs(jac-1)<1e-9)
add("concordance","SHA256 new barcode set",sha_set(new_keys)[:32],"-",True)
add("concordance","SHA256 frozen barcode set",sha_set(frz_keys)[:32],"-",True)
# per-donor concordance
conc_rows=[]
for s in sorted(set(wl["donor"].astype(str))):
    nk={k for k in new_keys if k.split("|")[1]==s}; fk={k for k in frz_keys if k.split("|")[1]==s}
    conc_rows.append(dict(dataset=DS,donor=s,n_new=len(nk),n_frozen=len(fk),
        intersection=len(nk&fk),new_only=len(nk-fk),frozen_only=len(fk-nk),
        jaccard=len(nk&fk)/len(nk|fk) if (nk|fk) else np.nan,
        sha256_new=sha_set(nk)[:32], sha256_frozen=sha_set(fk)[:32]))
pd.DataFrame(conc_rows).to_csv(f"{OUT}/cell_concordance_{DS}.tsv",sep="\t",index=False)
# scrublet reproducibility vs the frozen selection (QA only, never used to select)
if (SCR.status=="OK").all():
    scr_keep=~A.obs["scrublet_doublet"].values
    qc_keep=((A.obs["n_genes_by_counts"]>=500)&(A.obs["n_genes_by_counts"]<=7000)
             &(A.obs["pct_counts_mt"]<15)).values & scr_keep
    agree=float((qc_keep==sel).mean())
    add("scrublet_reproducibility","agreement between re-run QC+scrublet and the frozen whitelist",
        f"{agree:.4f}",">=0.98 desirable", agree>=0.98,
        "Scrublet is re-run for reproducibility QA ONLY; the primary object always uses the frozen whitelist. "
        "Any disagreement is reported here and, if used at all, only as a sensitivity version.")
else:
    add("scrublet_reproducibility","re-run comparability","scrublet failed for >=1 donor","all donors OK",False,
        "reported; the primary object is unaffected because selection uses the frozen whitelist")

sc.pp.filter_genes(Q, min_cells=3)
Q.layers["counts"]=sparse.csr_matrix(Q.X.copy())        # <<< TRUE RAW COUNTS (never rounded)
log(f"primary object: {Q.shape}; counts nnz={Q.layers['counts'].nnz}")

# ---------------------------------------------------------------- 4. normalise X only
sc.pp.normalize_total(Q, target_sum=1e4); sc.pp.log1p(Q)

# ---------------------------------------------------------------- 5. import frozen state by dataset+donor+barcode
wl_idx=wl.set_index("match_key")
mk=Q.obs["match_key"].values
matched=np.isin(mk, wl_idx.index)
add("state_import","matched by dataset+donor+orig_barcode",int(matched.sum()),Q.n_obs,matched.all())
add("state_import","duplicated keys in rebuilt object",int(pd.Series(mk).duplicated().sum()),0,
    pd.Series(mk).duplicated().sum()==0)
add("state_import","unmatched cells",int((~matched).sum()),0,(~matched).sum()==0)
for col,new in [("state_score","state_score"),("in_state","matrix_remodelling_state"),("leiden","leiden")]:
    Q.obs[new]=wl_idx[col].reindex(mk).values
Q.obs["matrix_remodelling_state"]=Q.obs["matrix_remodelling_state"].astype(bool)
Q.obs["NP_state"]=np.where(Q.obs["matrix_remodelling_state"],"matrix_remodelling","other_NP")
Q.obs["corrected_celltype"]="NP"
Q.obs["organism_ontology_term_id"]="NCBITaxon:9606"
Q.obs["pct_mt"]=Q.obs["pct_counts_mt"]
Q.obs["state_definition_source"]=("frozen sc_ANALYSIS_PLAN.md: fixed signature COL1A2/COL3A1/CTHRC1/TGFBI/"
    "COL5A2/COL6A3/SPARC/FSTL1/ITGB1, in-state = score > dataset Q75; IMPORTED from "+os.path.basename(CFG["whitelist"]))
# cell-level state label agreement (beyond prop_in_state)
lab_new=Q.obs["matrix_remodelling_state"].values
lab_frz=wl_idx["in_state"].reindex(mk).astype(bool).values
add("state_import","cell-level state label agreement",f"{float((lab_new==lab_frz).mean()):.6f}",1.0,
    bool((lab_new==lab_frz).all()))

# ---------------------------------------------------------------- 6. counts QA
C=Q.layers["counts"]; d=C.data
add("counts","no negative values",int((d<0).sum()),0,(d<0).sum()==0)
add("counts","no NaN/Inf",int((~np.isfinite(d)).sum()),0,np.all(np.isfinite(d)))
add("counts","nonzero values are integers",bool(np.allclose(d,np.round(d))),True,np.allclose(d,np.round(d)))
add("counts","sparse format retained",type(C).__name__,"csr_matrix",sparse.issparse(C))
add("counts","X is normalised (differs from counts)",
    bool(not np.allclose(Q.X.data[:2000],d[:2000])),True,not np.allclose(Q.X.data[:2000],d[:2000]))
# random 100 cells verified gene-by-gene against the raw source object A
rng=np.random.default_rng(20260816)
pick=rng.choice(Q.n_obs, size=min(100,Q.n_obs), replace=False)
srcpos=pd.Index(A.obs["match_key"]).get_indexer(Q.obs["match_key"].values[pick])
gene_pos=A.var_names.get_indexer(Q.var_names)
ok=0
for i,(qi,si) in enumerate(zip(pick,srcpos)):
    a=np.asarray(C[qi].todense()).ravel()
    b=np.asarray(A.X[si].todense()).ravel()[gene_pos]
    if np.array_equal(a,b): ok+=1
add("counts","random 100 cells match the raw source gene-by-gene",f"{ok}/{len(pick)}",f"{len(pick)}/{len(pick)}",ok==len(pick),
    "row-wise comparison only; the full matrix is never densified")
add("counts","total UMI in primary object",f"{float(C.sum()):.0f}","-",True)
add("dims","cells x genes",f"{Q.n_obs} x {Q.n_vars}","-",True)
add("dims","sparsity",f"{1-C.nnz/(C.shape[0]*C.shape[1]):.4f}","-",True)
add("ids","no duplicated barcodes",int(Q.obs_names.duplicated().sum()),0,Q.obs_names.duplicated().sum()==0)
for c in ["dataset","donor","grade","degen","original_sample"]:
    add("ids",f"no missing {c}",int(pd.isna(Q.obs[c]).sum()),0,pd.isna(Q.obs[c]).sum()==0)
# prop_in_state reconciliation
ref=pd.read_csv(CFG["qc_ref"])
for _,r in ref.iterrows():
    sub=Q.obs[Q.obs["donor"].astype(str)==str(r["donor"])]
    new=float(sub["matrix_remodelling_state"].mean()) if len(sub) else np.nan
    diff=abs(new-r["prop_in_state"]) if new==new else np.nan
    add("state",f"prop_in_state {r['donor']}",f"{new:.6f}",f"{r['prop_in_state']:.6f}",
        (diff==diff and diff<=1e-6), f"|diff|={diff:.2e}" if diff==diff else "not computable")
    add("state",f"n_cells {r['donor']}",len(sub),int(r["n_cells_qc"]),len(sub)==int(r["n_cells_qc"]))

# ---------------------------------------------------------------- 7. write
canon=f"{OUT}/{DS}_corrected_counts.h5ad"
Q.uns["rebuild"]=dict(built=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    source_canonical=CFG["canonical"], whitelist=CFG["whitelist"], whitelist_sha256=wl_sha,
    selection="frozen canonical QC whitelist (scrublet re-run only as reproducibility QA)",
    match_key="dataset|donor|original_barcode",
    note="X=log1p(CP10K); layers['counts']=raw counts as deposited (never rounded)")
Q.write(canon); c_sha=sha(canon)
S=ad.AnnData(sparse.csr_matrix(Q.layers["counts"].copy()), obs=Q.obs.copy(), var=Q.var.copy())
S.uns["scprint_input"]=dict(X="raw counts", derived_from=canon, derived_from_sha256=c_sha,
    organism="NCBITaxon:9606")
sp=f"{OUT}/{DS}_corrected_counts_scprint_input.h5ad"; S.write(sp)

# ---------------------------------------------------------------- 8. detectability
pre=pd.read_csv(f"{P}/preregistration/PREDECLARED_GENE_SETS.csv")
rows=[]
for g in sorted(set(pre.gene)):
    inmat=g in Q.var_names
    col=C[:,Q.var_names.get_loc(g)] if inmat else None
    for s,grp in Q.obs.groupby("donor", observed=True):
        idx=Q.obs_names.get_indexer(grp.index); n=len(idx)
        if inmat:
            sub=col[idx]; nz=int((sub>0).sum()); tot=float(sub.sum())
        else: nz, tot = 0, 0.0
        rows.append(dict(dataset=DS,gene=g,donor=str(s),in_matrix=inmat,n_cells=n,nonzero_cells=nz,
            detection_fraction=nz/n if n else 0.0, mean_raw_count=tot/n if n else 0.0,
            pseudobulk_count=tot, passes_gate=bool(nz>=10 and (nz/n if n else 0)>=0.01)))
det=pd.DataFrame(rows); det.to_csv(f"{OUT}/target_detectability_by_donor_{DS}.csv",index=False)

pd.DataFrame(qa).to_csv(f"{OUT}/h5ad_rebuild_QA_{DS}.tsv",sep="\t",index=False)
pd.DataFrame(src_records).to_csv(f"{OUT}/h5ad_rebuild_input_manifest_{DS}.tsv",sep="\t",index=False)
if dup_rows: pd.DataFrame(dup_rows).to_csv(f"{OUT}/duplicated_gene_resolution_{DS}.tsv",sep="\t",index=False)
nf=sum(1 for r in qa if r["verdict"]=="FAIL")
log(f"QA: {len(qa)-nf} PASS / {nf} FAIL")
for r in qa:
    if r["verdict"]=="FAIL": log(f"  FAIL: {r['item']} = {r['value']} (expected {r['expected']})")
log(f"wrote {canon} sha={c_sha[:16]}...")
for g in ["PIEZO1","TRPV4","YAP1","WWTR1"]:
    dd=det[det.gene==g]
    if len(dd): log(f"  {g}: gate {int(dd.passes_gate.sum())}/{dd.donor.nunique()} donors, "
                    f"median detection {dd.detection_fraction.median():.4f}")
print("REBUILD_DONE", DS)
