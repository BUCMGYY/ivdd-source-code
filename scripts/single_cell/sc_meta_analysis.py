#!/usr/bin/env python3
"""Task 5/6 — donor-level effect per dataset + random-effects meta-analysis (donor unit).
Primary estimand: per-donor proportion of cells in the mechano-fibroblast state, degenerate
vs non-degenerate. Per frozen plan: GSE165722 reported WITH and WITHOUT Sample2 (QC-passing
counter-example; cannot be excluded, so WITH is primary). NO per-cell p-values anywhere."""
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu, norm
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT="/path/to/user-home/ivdd_pipeline/results"

def cohen_d(a,b):  # a=degenerate, b=non-degenerate; +d = degen higher
    a=np.asarray(a,float); b=np.asarray(b,float); na,nb=len(a),len(b)
    sp=np.sqrt(((na-1)*a.var(ddof=1)+(nb-1)*b.var(ddof=1))/(na+nb-2))
    d=(a.mean()-b.mean())/sp if sp>0 else np.nan
    v=(na+nb)/(na*nb)+d**2/(2*(na+nb)) if not np.isnan(d) else np.nan
    return d,v,na,nb

def study(df,name):
    a=df.loc[df.degen=="degenerate","prop_in_state"].values
    b=df.loc[df.degen=="non_degenerate","prop_in_state"].values
    d,v,na,nb=cohen_d(a,b)
    try: U,p=mannwhitneyu(a,b,alternative="two-sided")
    except Exception: p=np.nan
    return dict(dataset=name,n_degen=na,n_nondegen=nb,mean_degen=a.mean(),mean_nondegen=b.mean(),
                cohen_d=d,var_d=v,ci_lo=d-1.96*np.sqrt(v),ci_hi=d+1.96*np.sqrt(v),mwu_p=p)

g1=pd.read_csv(f"{OUT}/sc_qc_per_donor_GSE165722.csv")
g2=pd.read_csv(f"{OUT}/sc_qc_per_donor_GSE244889.csv")

rows=[study(g1,"GSE165722 (with Sample2)"),
      study(g1[g1.donor!="Sample2"],"GSE165722 (without Sample2)"),
      study(g2,"GSE244889")]
eff=pd.DataFrame(rows); eff.to_csv(f"{OUT}/sc_donor_level_effects.csv",index=False)

def dl_meta(ds,vs):
    ds=np.asarray(ds,float); vs=np.asarray(vs,float); k=len(ds)
    w=1/vs; dfix=np.sum(w*ds)/np.sum(w)
    Q=np.sum(w*(ds-dfix)**2); C=np.sum(w)-np.sum(w**2)/np.sum(w)
    tau2=max(0,(Q-(k-1))/C) if C>0 else 0
    ws=1/(vs+tau2); dre=np.sum(ws*ds)/np.sum(ws); se=np.sqrt(1/np.sum(ws))
    z=dre/se; p=2*(1-norm.cdf(abs(z))); I2=max(0,(Q-(k-1))/Q)*100 if Q>0 else 0
    return dict(pooled_d=dre,se=se,ci_lo=dre-1.96*se,ci_hi=dre+1.96*se,z=z,p=p,I2=I2,Q=Q,tau2=tau2,k=k)

# primary meta: GSE165722(with Sample2) + GSE244889 ; sensitivity: without Sample2
prim=eff[eff.dataset.isin(["GSE165722 (with Sample2)","GSE244889"])]
sens=eff[eff.dataset.isin(["GSE165722 (without Sample2)","GSE244889"])]
m_prim=dl_meta(prim.cohen_d.values,prim.var_d.values)
m_sens=dl_meta(sens.cohen_d.values,sens.var_d.values)
meta=pd.DataFrame([{"analysis":"PRIMARY (with Sample2)",**m_prim},{"analysis":"sensitivity (without Sample2)",**m_sens}])
meta.to_csv(f"{OUT}/sc_meta_analysis.csv",index=False)

# power: n per group for 80% power at pooled d (two-sided a=0.05), balanced
def n_needed(d):
    return np.nan if (d is None or d==0 or np.isnan(d)) else int(np.ceil(2*((norm.ppf(0.975)+norm.ppf(0.8))/abs(d))**2))
with open(f"{OUT}/sc_power.md","w") as f:
    f.write("# Donor-level power (Task 5)\n\n")
    f.write(f"- PRIMARY pooled Cohen's d = {m_prim['pooled_d']:.3f} (95% CI {m_prim['ci_lo']:.3f}, {m_prim['ci_hi']:.3f}), p={m_prim['p']:.3f}, I²={m_prim['I2']:.0f}%\n")
    f.write(f"  - donors/group for 80% power at this d: **{n_needed(m_prim['pooled_d'])}** (have {int(prim.n_degen.sum())} degen / {int(prim.n_nondegen.sum())} non across datasets)\n")
    f.write(f"- SENSITIVITY (without Sample2) pooled d = {m_sens['pooled_d']:.3f} (95% CI {m_sens['ci_lo']:.3f}, {m_sens['ci_hi']:.3f}), p={m_sens['p']:.3f}\n")
    f.write(f"  - donors/group for 80% power: {n_needed(m_sens['pooled_d'])}\n")

# forest plot
fig,ax=plt.subplots(figsize=(8.4,3.6))
lab=list(eff.dataset)+["— meta (PRIMARY)","— meta (sensitivity)"]
d=list(eff.cohen_d)+[m_prim['pooled_d'],m_sens['pooled_d']]
lo=list(eff.ci_lo)+[m_prim['ci_lo'],m_sens['ci_lo']]; hi=list(eff.ci_hi)+[m_prim['ci_hi'],m_sens['ci_hi']]
y=np.arange(len(lab))[::-1]
cols=["#2a78d6"]*len(eff)+["#0b0b0b","#898781"]
for yi,di,l,h,c in zip(y,d,lo,hi,cols):
    ax.plot([l,h],[yi,yi],color=c,lw=2); ax.scatter([di],[yi],s=60,color=c,zorder=3,marker="D")
ax.axvline(0,color="#c3c2b7",ls="--",lw=1)
ax.set_yticks(y); ax.set_yticklabels(lab,fontsize=9); ax.set_xlabel("Cohen's d (per-donor % in mechano-fibroblast state: degenerate − non-degenerate)")
ax.set_title("Donor-level meta-analysis of the mechano-fibroblast state vs degeneration\n(GSE165722 + GSE244889; 15 donors; +d = higher in degeneration)",fontsize=10)
for s in ["top","right","left"]: ax.spines[s].set_visible(False)
ax.grid(axis="x",alpha=0.25)
fig.tight_layout(); fig.savefig(f"{OUT}/sc_forest_meta.png",dpi=200)

print("=== per-dataset donor-level effects ===")
print(eff[["dataset","n_degen","n_nondegen","mean_degen","mean_nondegen","cohen_d","ci_lo","ci_hi","mwu_p"]].round(3).to_string(index=False))
print("\n=== random-effects meta (donor unit) ===")
print(meta[["analysis","pooled_d","ci_lo","ci_hi","p","I2","k"]].round(3).to_string(index=False))
print("\nwrote sc_donor_level_effects.csv, sc_meta_analysis.csv, sc_power.md, sc_forest_meta.png")
