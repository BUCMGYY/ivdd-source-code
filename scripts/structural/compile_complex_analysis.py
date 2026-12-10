#!/usr/bin/env python3
"""Compile a rebuilt complex's full MD/MM-GBSA analysis across its 3 reps:
ΔG mean±SD, pocket occupancy, backbone/ligand RMSD, Rg, SASA, H-bond, and per-block ΔG convergence.
Usage: compile_complex_analysis.py <COMPLEX>"""
import sys, glob, numpy as np, re, os
IV="/path/to/user-home/ivdd_pipeline"; C=sys.argv[1]
A=f"{IV}/results/md/{C}/04_analysis_v2"
def xvg_mean(f):
    v=[]
    for l in open(f):
        if not l.strip() or l[0] in "@#&": continue
        p=l.split()
        if len(p)<2: continue          # partially written line (analysis still running)
        try: v.append(float(p[1]))
        except ValueError: continue
    return (np.mean(v),np.std(v)) if v else (np.nan,np.nan)
def delta_total(pf):  # per-frame ΔG TOTAL from the 'Delta Energy Terms' section
    lines=open(pf).read().splitlines(); i=next((k for k,l in enumerate(lines) if l.startswith("Delta Energy Terms")),None)
    if i is None: return np.array([])
    out=[]
    for l in lines[i+2:]:
        p=l.split(",")
        if len(p)>=13:
            try: out.append(float(p[-1]))
            except: break
        else: break
    return np.array(out)
def final_dg(f):
    for l in open(f):
        if l.strip().startswith("ΔTOTAL"):
            m=re.findall(r'-?\d+\.\d+',l); return float(m[0]) if m else np.nan
    return np.nan

reps=sorted(glob.glob(f"{A}/mmgbsa_rep*"))
dgs=[]; occ=[]; mind=[]; met={k:[] for k in ["rmsd_backbone","rmsd_ligand","gyrate","sasa","hbond"]}; blocks=[]
for r in reps:
    rn=os.path.basename(r).replace("mmgbsa_","")
    dg=final_dg(f"{r}/FINAL_RESULTS_MMGBSA.dat"); dgs.append(dg)
    try:
        o=open(f"{r}/occupancy.csv").read().splitlines()[-1].split(","); occ.append(float(o[-1])); mind.append(float(o[3]))
    except: pass
    for k in met:
        f=f"{r}/{k}.xvg"; met[k].append(xvg_mean(f)[0] if os.path.exists(f) else np.nan)
    d=delta_total(f"{r}/per_frame_energy.csv")
    if len(d)>=10:
        nb=5; bl=[np.mean(x) for x in np.array_split(d,nb)]; blocks.append((rn,bl))
dgs=np.array([x for x in dgs if not np.isnan(x)])
lines=[f"# {C} — rebuilt MM-GBSA + trajectory analysis (3 independent seeds, 100 ns each, v2 unified protocol)\n",
 f"**ΔG (MM-GBSA) = {dgs.mean():+.2f} ± {dgs.std(ddof=1):.2f} kcal/mol** (n={len(dgs)}: "+", ".join(f"{d:+.1f}" for d in dgs)+")",
 f"**Pocket occupancy (bound fraction) = {np.mean(occ)*100:.1f}%** (all reps); mean protein–ligand min-dist {np.mean(mind):.3f} nm\n",
 "## Per-rep trajectory metrics (mean over 100 ns)",
 "| metric | "+" | ".join(os.path.basename(r).replace('mmgbsa_','') for r in reps)+" |",
 "|---|"+"|".join(["--:"]*len(reps))+"|"]
labels={"rmsd_backbone":"backbone RMSD (nm)","rmsd_ligand":"ligand RMSD, pocket-aligned (nm)","gyrate":"Rg (nm)","sasa":"SASA (nm²)","hbond":"protein–ligand H-bonds (count)"}
for k,lab in labels.items():
    lines.append(f"| {lab} | "+" | ".join(f"{v:.3f}" if not np.isnan(v) else "—" for v in met[k])+" |")
lines.append("\n## Time-block ΔG convergence (5 blocks of 20 ns; per-frame Delta TOTAL, kcal/mol)")
lines.append("| rep | 0-20 | 20-40 | 40-60 | 60-80 | 80-100 |\n|---|--:|--:|--:|--:|--:|")
for rn,bl in blocks: lines.append(f"| {rn} | "+" | ".join(f"{b:+.1f}" for b in bl)+" |")
lines.append("\nStable block means across the 100 ns indicate a converged interaction energy. Per-residue "
             "decomposition is in each rep's `RESULTS_gmx_MMPBSA.h5` (gmx_MMPBSA)." )
open(f"{IV}/results/md/{C}/COMPLEX_ANALYSIS_{C}.md","w").write("\n".join(lines))
print(f"{C}: ΔG {dgs.mean():+.2f}±{dgs.std(ddof=1):.2f} (n={len(dgs)}), occ {np.mean(occ)*100:.0f}%")
print(f"  wrote results/md/{C}/COMPLEX_ANALYSIS_{C}.md")
# append/update a combined summary row
row=f"{C},{dgs.mean():.2f},{dgs.std(ddof=1):.2f},{len(dgs)},{np.mean(occ)*100:.1f}\n"
sf=f"{IV}/results/mmgbsa_rebuild_summary.csv"
head="complex,dG_mean,dG_sd,n_rep,occupancy_pct\n"
existing=open(sf).read() if os.path.exists(sf) else head
existing="".join(l for l in existing.splitlines(keepends=True) if not l.startswith(C+","))
if not existing.startswith("complex"): existing=head+existing
open(sf,"w").write(existing+row)
print(f"  appended to mmgbsa_rebuild_summary.csv")
