#!/usr/bin/env python3
"""Task 2 — re-annotate GSE199866 with curated marker panels (the old labels put
13,948/13,992 cells as AF/Fibroblast; only 9 of 7,627 NP-tissue cells got an NP identity).
Cluster-level assignment by highest mean marker-panel score. Confusion vs old labels.
Re-scope: GSE199866 is used ONLY to define/describe cell states — never condition tests."""
import warnings; warnings.simplefilter("ignore")
import numpy as np, pandas as pd, scanpy as sc
IV="/path/to/user-home/ivdd_pipeline"
ad=sc.read_h5ad(f"{IV}/results/GSE199866_refined.h5ad")
PANELS={
 "NP/Chondrocyte":["ACAN","COL2A1","SOX9","KRT19","CD24"],
 "AF/Fibroblast":["COL1A1","COL1A2","DCN","LUM"],
 "Endothelial":["PECAM1"],
 "Immune":["PTPRC","CD68"],
 "Pericyte/SMC":["RGS5","ACTA2"],
}
key="leiden" if "leiden" in ad.obs else [c for c in ad.obs if "leiden" in c.lower()][0]
oldcol=next((c for c in ("celltype","celltype_refined","cell_type") if c in ad.obs), None)
print("cells",ad.n_obs,"| leiden",ad.obs[key].nunique(),"| old label col:",oldcol,"| X.max=%.2f"%float(ad.X.max()))

# score panels (only genes present)
for ct,gs in PANELS.items():
    present=[g for g in gs if g in ad.var_names]
    sc.tl.score_genes(ad,present,score_name=f"sc_{ct}") if present else ad.obs.__setitem__(f"sc_{ct}",np.nan)
    print(f"  {ct}: {len(present)}/{len(gs)} markers present {present}")

# cluster-level assignment = panel with highest mean score in that cluster
scols=[f"sc_{ct}" for ct in PANELS]
clmean=ad.obs.groupby(key)[scols].mean()
cl2type={cl: scols[int(np.argmax(row.values))].replace("sc_","") for cl,row in clmean.iterrows()}
ad.obs["celltype_v2"]=ad.obs[key].map(cl2type)

# per-tissue sanity: NP tissue should now recover NP/chondrocyte
tcol=next((c for c in ("tissue","Tissue") if c in ad.obs), None)
out=ad.obs[[key]+([tcol] if tcol else [])+([oldcol] if oldcol else [])+["celltype_v2"]].copy()
out.to_csv(f"{IV}/results/sc_annotation_GSE199866_v2.csv")

print("\n=== new cell-type counts ===")
print(ad.obs["celltype_v2"].value_counts().to_string())
if oldcol:
    print("\n=== confusion (old -> new) ===")
    print(pd.crosstab(ad.obs[oldcol],ad.obs["celltype_v2"]).to_string())
if tcol:
    print(f"\n=== among NP-tissue cells: old NP-id vs new NP-id ===")
    npcells=ad.obs[ad.obs[tcol].astype(str).str.upper().str.contains("NP")]
    old_np=int(npcells[oldcol].astype(str).str.contains("NP|Chond",case=False).sum()) if oldcol else -1
    new_np=int(npcells["celltype_v2"].str.contains("NP|Chond").sum())
    print(f"  NP-tissue cells={len(npcells)}; old NP/chondro id={old_np}; new NP/chondro id={new_np}")
print("\nwrote sc_annotation_GSE199866_v2.csv")
