#!/usr/bin/env python3
"""Membrane-footprint depth for a Martini PIEZO1 bilayer trajectory.

depth(frame) = <z of PO4 within R_NEAR of the protein axis>
             - <z of PO4 beyond R_FAR from the protein axis>
A negative depth means the bilayer sits LOWER near the protein than in the far
field -- i.e. PIEZO1 pulls the membrane into a dome/footprint.

Design notes so rep1 and rep2 are measured identically:
  * protein axis = xy centre of the BB (backbone) beads, recomputed per frame
  * radial distance uses the xy minimum image (membrane is periodic in xy)
  * z is de-wrapped about the median PO4 z each frame so a bilayer that straddles
    the z boundary is not mismeasured; the near-minus-far difference is in any case
    invariant to a global z shift
  * only the equilibrated tail (last EQFRAC of frames) is averaged
Reports mean +/- SD over the analysed frames.  Units printed in nm.

Usage: footprint_depth.py <tpr> <xtc> <label>
"""
import sys
import numpy as np
import MDAnalysis as mda

R_NEAR = 50.0    # Angstrom  (< 5 nm of the axis = "under the protein")
R_FAR  = 160.0   # Angstrom  (> 16 nm = flat far field)
EQFRAC = 0.75    # analyse the last 75% of frames

def main():
    tpr, xtc, label = sys.argv[1], sys.argv[2], sys.argv[3]
    u = mda.Universe(tpr, xtc)
    bb  = u.select_atoms("name BB")
    po4 = u.select_atoms("name PO4")
    if len(bb) == 0 or len(po4) == 0:
        sys.exit(f"!! missing beads: BB={len(bb)} PO4={len(po4)}")

    n = len(u.trajectory)
    start = int(n * (1.0 - EQFRAC))
    depths = []
    n_near = n_far = 0
    box_warn = False
    for ts in u.trajectory[start:]:
        Lx, Ly, Lz = ts.dimensions[:3]
        if R_FAR * 2 > min(Lx, Ly):
            box_warn = True
        cx = bb.positions[:, 0].mean()
        cy = bb.positions[:, 1].mean()
        p = po4.positions
        dx = p[:, 0] - cx; dx -= Lx * np.round(dx / Lx)
        dy = p[:, 1] - cy; dy -= Ly * np.round(dy / Ly)
        r = np.sqrt(dx * dx + dy * dy)
        z = p[:, 2].copy()
        m = np.median(z)
        z -= Lz * np.round((z - m) / Lz)          # de-wrap about median
        near = z[r < R_NEAR]
        far  = z[r > R_FAR]
        if len(near) == 0 or len(far) == 0:
            continue
        n_near += len(near); n_far += len(far)
        depths.append((near.mean() - far.mean()) / 10.0)   # A -> nm

    depths = np.array(depths)
    if depths.size == 0:
        sys.exit("!! no frame had both a near and a far PO4 population "
                 "(box too small for R_FAR?)")
    print(f"label={label}")
    print(f"frames_analysed={depths.size} (of {n}, tail {int(EQFRAC*100)}%)")
    print(f"mean_near_PO4_per_frame={n_near/depths.size:.0f} "
          f"far={n_far/depths.size:.0f}")
    if box_warn:
        print("WARNING: R_FAR*2 exceeds the box xy extent in >=1 frame; "
              "far-field may include wrapped lipids")
    print(f"FOOTPRINT_DEPTH_nm={depths.mean():.3f} +/- {depths.std():.3f}")
    # machine-readable line for the caller
    print(f"CSV,{label},{depths.size},{depths.mean():.4f},{depths.std():.4f}")

if __name__ == "__main__":
    main()
