#!/usr/bin/env python3
"""PIEZO1 atomistic production-window stability analysis (z-dewrapped).

Available trajectory legs = md_traj_cuda_p4.dcd (ends at 99 ns) + p5.dcd (99->200 ns);
the 0->~54 ns leg (p2) is an empty file, so this analysis covers the FINAL ~146 ns of
the 200 ns run (absolute t ~= 54 -> 200 ns). 100 ps/frame; topology .prmtop, 1.14M atoms.

System is physically healthy across the window: box volume ~11305 nm^3 and density
~1.0155 g/mL are constant (checked from md_log). The anisotropic barostat trades box z
for xy at constant volume, so PO4 z must be de-wrapped about the per-frame median (as in
the CG footprint script) before any leaflet/thickness metric.

Per frame (strided):
  * CA-RMSD vs the first analysed frame, Kabsch superposition on 4626 protein CA.
  * protein Rg (backbone) -- global compactness.
  * membrane-embedded CA fraction: de-wrap z about median P31; midplane = median;
    upper/lower leaflet = P31 above/below; embedded CA has lower_mean < z < upper_mean.
  * bilayer P-P thickness = mean(upper P z) - mean(lower P z) after de-wrap.
"""
import sys
import numpy as np
import MDAnalysis as mda
from MDAnalysis.analysis.rms import rmsd

PRM = "bilayer_6B3R_min_heavy.prmtop"
DCDS = ["md_traj_cuda_p4.dcd", "md_traj_cuda_p5.dcd"]
STRIDE = int(sys.argv[1]) if len(sys.argv) > 1 else 3
DT_NS = 0.1
T_END = 200.0        # last frame is the 200 ns endpoint
OUT = "results_piezo1_stability.csv"

u = mda.Universe(PRM, DCDS)
ca = u.select_atoms("protein and name CA")
bb = u.select_atoms("protein and backbone")
p31 = u.select_atoms("name P31")
nca = ca.n_atoms
Nfull = len(u.trajectory)
t0 = T_END - (Nfull - 1) * DT_NS
print(f"atoms={u.atoms.n_atoms} CA={nca} P31={p31.n_atoms} frames={Nfull} "
      f"stride={STRIDE} | window abs t ~= {t0:.1f} -> {T_END:.1f} ns", flush=True)

u.trajectory[0]
ref = ca.positions.copy()

rows = []
for i, ts in enumerate(u.trajectory[::STRIDE]):
    g = i * STRIDE
    t_ns = T_END - (Nfull - 1 - g) * DT_NS
    cap = ca.positions
    r = rmsd(cap, ref, center=True, superposition=True)
    rg = bb.radius_of_gyration()
    Lz = ts.dimensions[2]
    pz = p31.positions[:, 2].copy()
    m = np.median(pz)
    pz -= Lz * np.round((pz - m) / Lz)          # de-wrap about median
    mid = np.median(pz)
    up = pz[pz >= mid]; lo = pz[pz < mid]
    z_hi = up.mean(); z_lo = lo.mean()
    caz = cap[:, 2].copy()
    caz -= Lz * np.round((caz - m) / Lz)         # de-wrap CA about same ref
    frac = np.count_nonzero((caz > z_lo) & (caz < z_hi)) / nca
    rows.append((t_ns, r, rg, frac, z_hi - z_lo))
    if i % 40 == 0:
        print(f"  t={t_ns:6.1f} ns  RMSD={r:5.2f}  Rg={rg:6.2f}  "
              f"memb={frac:5.3f}  thick={z_hi-z_lo:5.1f}", flush=True)

a = np.array(rows)
np.savetxt(OUT, a, delimiter=",",
           header="time_ns,ca_rmsd_A,rg_A,memb_ca_frac,pp_thickness_A", comments="")
print(f"\nwrote {OUT} ({len(a)} rows)")

# last-50-ns window for a plateau statement
last50 = a[a[:, 0] >= (T_END - 50)]
def ms(col, arr=a): return arr[:, col].mean(), arr[:, col].std()
rm, rs = ms(1, last50); fm, fs = ms(3, last50); tm, tsd = ms(4, last50); gm, gs = ms(2, last50)
print(f"\n=== PIEZO1 atomistic stability, last 50 ns (t {T_END-50:.0f}-{T_END:.0f} ns) ===")
print(f"CA-RMSD          : {rm:.2f} +/- {rs:.2f} A")
print(f"protein Rg (bb)  : {gm:.2f} +/- {gs:.2f} A")
print(f"membrane CA frac : {fm:.3f} +/- {fs:.3f}")
print(f"P-P thickness    : {tm:.1f} +/- {tsd:.1f} A")
# RMSD drift over last 50 ns
sl = np.polyfit(last50[:, 0], last50[:, 1], 1)[0]
print(f"RMSD drift (last50): {sl*50:+.2f} A over 50 ns  "
      f"-> {'PLATEAUED' if abs(sl)*50 < 0.5 else 'still creeping'}")
print(f"full-window RMSD range: {a[0,1]:.2f} (ref) -> {a[-1,1]:.2f} A; "
      f"membrane frac {a[0,3]:.3f} -> {a[-1,3]:.3f}")
