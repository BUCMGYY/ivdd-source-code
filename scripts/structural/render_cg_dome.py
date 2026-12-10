#!/usr/bin/env python3
"""Fig 9 supplement: PIEZO1 CG membrane-footprint side view (the dome).
Accumulate (radial distance r from protein BB axis, dewrapped z about the
bilayer midplane) for all PO4 beads over the equilibrated tail, exactly the
geometry used by footprint_depth.py. Shows the bilayer dipping toward PIEZO1."""
import numpy as np, MDAnalysis as mda
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

TPR="/path/to/user-home/martini3/prod.tpr"; XTC="/path/to/user-home/martini3/prod.xtc"
SURF="#fcfcfb"; INK="#0b0b0b"; INK2="#52514e"; MUTED="#898781"; GRID="#e1e0d9"
BLUE="#2a78d6"; ORANGE="#eb6834"
EQ=0.75; STRIDE=8

u=mda.Universe(TPR,XTC); bb=u.select_atoms("name BB"); po4=u.select_atoms("name PO4")
n=len(u.trajectory); start=int(n*(1-EQ))
R=[]; Z=[]
for ts in u.trajectory[start::STRIDE]:
    Lx,Ly,Lz=ts.dimensions[:3]
    cx,cy=bb.positions[:,0].mean(),bb.positions[:,1].mean()
    p=po4.positions
    dx=p[:,0]-cx; dx-=Lx*np.round(dx/Lx)
    dy=p[:,1]-cy; dy-=Ly*np.round(dy/Ly)
    r=np.sqrt(dx*dx+dy*dy)/10.0                    # nm
    z=p[:,2].copy(); m=np.median(z); z-=Lz*np.round((z-m)/Lz)
    z=(z-np.median(z))/10.0                        # nm, centred on midplane
    R.append(r); Z.append(z)
R=np.concatenate(R); Z=np.concatenate(Z)

# per-leaflet radial mean profile
up=Z>=0; lo=Z<0
edges=np.arange(0,R.max()+0.5,0.6); ctrs=(edges[:-1]+edges[1:])/2
def prof(mask):
    idx=np.digitize(R[mask],edges)-1; zz=Z[mask]
    mean=np.array([zz[idx==i].mean() if np.any(idx==i) else np.nan for i in range(len(ctrs))])
    return mean
mu_up,mu_lo=prof(up),prof(lo)

fig,ax=plt.subplots(figsize=(8.2,5.2))
ax.set_facecolor(SURF)
hb=ax.hexbin(R,Z,gridsize=60,cmap="Blues",bins="log",mincnt=1,linewidths=0)
ax.plot(ctrs,mu_up,color=BLUE,lw=2.2,zorder=5,label="upper leaflet ⟨z⟩")
ax.plot(ctrs,mu_lo,color=ORANGE,lw=2.2,zorder=5,label="lower leaflet ⟨z⟩")
# near / far zones
ax.axvspan(0,5,color="#eb6834",alpha=0.07,zorder=0)
ax.axvspan(16,R.max(),color="#2a78d6",alpha=0.06,zorder=0)
ax.text(2.5,Z.max()*0.92,"near\n(<5 nm)",ha="center",fontsize=9,color=INK2)
ax.text((16+R.max())/2,Z.max()*0.92,"far field (>16 nm)",ha="center",fontsize=9,color=INK2)
# footprint annotation, EXACT footprint_depth.py pooled definition:
# mean z of PO4 with r<5 nm  minus  mean z of PO4 with r>16 nm
znear=Z[R<5].mean(); zfar=Z[R>16].mean(); depth=znear-zfar
ax.annotate("",xy=(3.0,znear),xytext=(3.0,zfar),
            arrowprops=dict(arrowstyle="<->",color=INK,lw=1.6))
ax.text(3.5,(znear+zfar)/2,f"footprint\n{depth:.1f} nm (rep1)\nfinal −2.9 ± 0.3 (n=3)",
        fontsize=9.5,color=INK,fontweight="bold",va="center")
ax.axhline(zfar,color=MUTED,lw=1.0,ls="--",zorder=1)

ax.set_xlabel("radial distance from PIEZO1 axis (nm)")
ax.set_ylabel("z relative to far-field midplane (nm)")
ax.set_title("PIEZO1 pulls the bilayer into a footprint (Martini-3 CG, 2 µs, equilibrated tail)",
             fontsize=11,color=INK)
ax.grid(color=GRID,lw=0.7,zorder=0); ax.set_axisbelow(True)
for s in ["top","right"]: ax.spines[s].set_visible(False)
ax.legend(loc="lower right",frameon=False,fontsize=9)
cb=fig.colorbar(hb,ax=ax,pad=0.01); cb.set_label("PO4 bead density (log)",fontsize=9,color=INK2)
cb.ax.tick_params(labelsize=8,color=MUTED)
fig.tight_layout(); fig.savefig("/path/to/user-home/martini3/cg_dome_fig9supp.png",dpi=200)
print(f"wrote cg_dome_fig9supp.png  frames_used={len(range(start,n,STRIDE))}  "
      f"znear={znear:.2f} zfar={zfar:.2f} depth={znear-zfar:.2f} nm")
