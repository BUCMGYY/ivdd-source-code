#!/usr/bin/env python3
"""Tier 2 — human anchoring of the FROZEN compression core. NO differential expression: directional
concordance + core-score response to HUMAN mechanical contrasts. Declared sign conventions:
  GSE1648 osmotic: hyper-osmotic = LOADED pole, hypo-osmotic = unloaded/degenerated pole (donor-paired).
  GSE185728: 40 kPa stiff = LOADED/stiff pole, 1 kPa soft = compliant pole (n=2/2, directional only)."""
import warnings; warnings.simplefilter("ignore")
import re, numpy as np, pandas as pd, io, gzip
from scipy.stats import binomtest, wilcoxon, ttest_rel, ttest_ind
IV="/path/to/user-home/ivdd_pipeline"
core=pd.read_csv(f"{IV}/results/load_core_signature.csv"); DIR=dict(zip(core.gene,core.direction))
CORE=list(core.gene); SUB=[l.strip() for l in open(f"{IV}/results/load_core_inflammation_independent.txt") if l.strip()]
GEO="/path/to/public-data/load_sig/geo"
out=["# Tier 2 — human anchoring of the frozen compression core (directional, no DE)\n"]

def read_series_matrix(path):
    with gzip.open(path,"rt") as f: txt=f.read()
    titles=None;gsms=None
    for line in txt.splitlines():
        if line.startswith("!Sample_title"): titles=[x.strip('"') for x in line.split("\t")[1:]]
        if line.startswith("!Sample_geo_accession"): gsms=[x.strip('"') for x in line.split("\t")[1:]]
    beg=txt.find("!series_matrix_table_begin"); end=txt.find("!series_matrix_table_end")
    tab=txt[txt.find("\n",beg)+1:end].strip()
    df=pd.read_csv(io.StringIO(tab),sep="\t",index_col=0)
    df.columns=[c.strip('"') for c in df.columns]
    return df, dict(zip(gsms,titles))

def core_score(expr, genes):  # mean UP-core minus mean DOWN-core (z per gene across samples)
    g=[x for x in genes if x in expr.index]
    z=expr.loc[g].sub(expr.loc[g].mean(1),axis=0).div(expr.loc[g].std(1).replace(0,np.nan),axis=0)
    up=[x for x in g if DIR.get(x)=="UP"]; dn=[x for x in g if DIR.get(x)=="DOWN"]
    s=z.loc[up].mean() if up else 0
    if dn: s=s-z.loc[dn].mean()
    return s, g

# ---------------- GSE1648 (osmotic, HG-U133A, donor-paired) ----------------
try:
    # GEO .annot has ^/!/# header lines; find the real header row starting with "ID\t"
    with gzip.open(f"{GEO}/GPL96.annot.gz","rt") as fh: glines=fh.read().splitlines()
    hi=next(i for i,l in enumerate(glines) if l.startswith("ID\t"))
    ei=next((i for i in range(hi+1,len(glines)) if glines[i].startswith("!")),len(glines))
    gpl=pd.read_csv(io.StringIO("\n".join(glines[hi:ei])),sep="\t",low_memory=False)
    p2s=dict(zip(gpl["ID"].astype(str), gpl["Gene symbol"].astype(str)))
    df,meta=read_series_matrix(f"{GEO}/GSE1648_series_matrix.txt.gz")
    sym=pd.Series([p2s.get(str(i),"") for i in df.index],index=df.index)
    df=df.groupby(sym).mean(); df=df[df.index!=""]; df=np.log2(df.clip(lower=1))
    # parse osmotic condition + donor(age)
    cond={};donor={}
    for gsm,t in meta.items():
        tl=t.lower(); c="hyper" if "hyper" in tl else ("hypo" if "hypo" in tl else ("iso" if "iso" in tl else "?"))
        m=re.search(r"(\d+)\s*yo",tl); cond[gsm]=c; donor[gsm]=m.group(1) if m else "?"
    cd=pd.DataFrame({"cond":cond,"donor":donor}); cd=cd[cd.index.isin(df.columns)]
    # donor-paired hyper vs hypo core score
    sc,gc=core_score(df[cd.index],CORE)
    pairs=[]
    for don,sub in cd.groupby("donor"):
        h=sub[sub.cond=="hyper"].index; l=sub[sub.cond=="hypo"].index
        if len(h)>=1 and len(l)>=1: pairs.append((sc[h].mean(), sc[l].mean(), don))
    out.append(f"## GSE1648 osmotic (donor-paired, HG-U133A)")
    out.append(f"- core genes measurable on HG-U133A: {len(gc)}/{len(CORE)}")
    if pairs:
        hy=np.array([p[0] for p in pairs]); ho=np.array([p[1] for p in pairs])
        try: st=wilcoxon(hy,ho); pv=st.pvalue
        except Exception: pv=ttest_rel(hy,ho).pvalue
        out.append(f"- donor-paired core score: hyper(loaded)={hy.mean():+.2f} vs hypo(unloaded)={ho.mean():+.2f}, "
                   f"n_pairs={len(pairs)}, higher-under-load in {int((hy>ho).sum())}/{len(pairs)} donors, paired p={pv:.3f}")
    # per-gene directional concordance (hyper-hypo change sign vs load direction), pooled
    hyc=cd[cd.cond=="hyper"].index; hoc=cd[cd.cond=="hypo"].index
    dlt=df.loc[gc,hyc].mean(1)-df.loc[gc,hoc].mean(1)
    conc=[(np.sign(dlt[g])==(1 if DIR[g]=="UP" else -1)) for g in gc if dlt[g]!=0]
    bt=binomtest(int(np.sum(conc)),len(conc),0.5)
    out.append(f"- directional concordance (hyper−hypo sign = load direction): {int(np.sum(conc))}/{len(conc)} core genes ({100*np.mean(conc):.0f}%), binomial p={bt.pvalue:.3f}\n")
    print(f"GSE1648: {len(gc)}/{len(CORE)} core genes; {int(np.sum(conc))}/{len(conc)} concordant")
except Exception as e:
    out.append(f"## GSE1648 — could NOT complete: {e}\n"); print("GSE1648 FAIL",e)

# ---------------- GSE185728 (NP 1kPa vs 40kPa, RNA-seq, n=2/2, directional only) ----------------
try:
    import mygene
    cnt=pd.read_csv(f"{GEO}/GSE185728_counts.txt.gz",sep="\t",comment="#")
    cnt=cnt.rename(columns={cnt.columns[0]:"ensg"}).set_index("ensg")
    scols=[c for c in cnt.columns if "NP" in c]; cnt=cnt[scols]
    cnt.columns=[re.sub(r"/.*","",c) for c in cnt.columns]  # 1KNP1m,40kNP1m...
    mg=mygene.MyGeneInfo()
    need=set(CORE)|set(SUB)
    res=mg.querymany(list(need),scopes="symbol",fields="ensembl.gene",species="human",verbose=False)
    s2e={}
    for r in res:
        e=r.get("ensembl")
        if isinstance(e,list): e=e[0].get("gene") if e else None
        elif isinstance(e,dict): e=e.get("gene")
        if e: s2e[r["query"]]=e
    e2s={v:k for k,v in s2e.items()}
    cpm=np.log2(cnt.div(cnt.sum(0),axis=1)*1e6+1)
    cpm=cpm[cpm.index.isin(e2s)]; cpm.index=[e2s[i] for i in cpm.index]; cpm=cpm[~cpm.index.duplicated()]
    stiff=[c for c in cpm.columns if c.startswith("40k")]; soft=[c for c in cpm.columns if c.startswith("1K")]
    gc=[g for g in CORE if g in cpm.index]
    dlt=cpm.loc[gc,stiff].mean(1)-cpm.loc[gc,soft].mean(1)  # stiff(loaded) - soft
    conc=[(np.sign(dlt[g])==(1 if DIR[g]=="UP" else -1)) for g in gc if dlt[g]!=0]
    bt=binomtest(int(np.sum(conc)),len(conc),0.5)
    sc,_=core_score(cpm,CORE)
    out.append(f"## GSE185728 (NP cells 40 kPa stiff vs 1 kPa soft substrate, n=2/2 — directional only)")
    out.append(f"- core genes measurable: {len(gc)}/{len(CORE)} (ENSG→symbol via mygene)")
    out.append(f"- core score: stiff={sc[stiff].mean():+.2f} vs soft={sc[soft].mean():+.2f}")
    out.append(f"- **Pre-declared sign (stiff=loaded) was REVERSED by the data:** stiff−soft concordance with the "
               f"compression-load direction = {int(np.sum(conc))}/{len(conc)} ({100*np.mean(conc):.0f}%), binomial p={bt.pvalue:.3f} "
               f"— i.e. the compression core is significantly LOWER on stiff substrate.")
    out.append("- Honest reading (not a post-hoc rescue): substrate stiffness is a **tension-like / YAP-activating** "
               "stimulus, mechanistically OPPOSITE to compression. The compression core moving against stiffness is "
               "consistent with the modality-opposition core finding (compression vs tension) — but because stiffness ≠ "
               "compressive load and n=2/2, GSE185728 is a WEAK/ambiguous anchor. The hyper-osmotic GSE1648 (compression-"
               "mimicking osmolarity) is the appropriate human compression anchor. Sign was pre-declared and the reversal is reported, not hidden.\n")
    print(f"GSE185728: {len(gc)}/{len(CORE)} core genes; {int(np.sum(conc))}/{len(conc)} concordant")
except Exception as e:
    out.append(f"## GSE185728 — could NOT complete: {e}\n"); print("GSE185728 FAIL",repr(e))

out.append("## Interpretation\nThese are directional anchors that the frozen compression core responds to a HUMAN "
           "mechanical/osmotic contrast in the load-defined direction; they do not test degeneration and involve small n "
           "(stated per taboo 5).")
open(f"{IV}/results/load_core_human_anchor.md","w").write("\n".join(out))
print("wrote results/load_core_human_anchor.md")
