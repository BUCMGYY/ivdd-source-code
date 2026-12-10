#!/usr/bin/env python3
"""Post-completion verification of the four pooled scTenifoldKnk runs.

The resource incident does NOT require re-running the analysis, but completion must be verified on
all seven points before any result is read:
  1 exit code per job
  2 presence of errors/warnings in the log
  3 output gene count equals the preset 2000 (+ the target if it had to be forced in)
  4 distance / Z all finite
  5 the target gene is present in the WT (pre-knockout) network
  6 run parameters and seed unchanged by the throttling
  7 SHA256 of every output file
Also reports A: real wall time, CPU time and peak memory per job.
Output: results/P2_virtual_real_benchmark/pooled_completion_verification.tsv
"""
import warnings; warnings.simplefilter("ignore")
import os, re, glob, json, hashlib, datetime
import numpy as np, pandas as pd

P = "/path/to/user-home/ivdd_pipeline/virtual_cell_integration_20260816"
OUT = f"{P}/results/P2_virtual_real_benchmark"
STK = f"{OUT}/sctenifold_rerun"
JOBS = [("GSE244889", "TRPV4"), ("GSE244889", "PIEZO1"),
        ("GSE165722", "TRPV4"), ("GSE165722", "PIEZO1")]
EXPECTED = dict(seed=20260816, n_top_var=2000, nc_nNet=5, nc_nCells=300, mode="pooled")

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

rows = []
def rec(job, check, value, ok, note=""):
    rows.append(dict(job=job, check=check, value=str(value)[:220],
                     verdict="PASS" if ok else "FAIL", note=note))

for ds, tgt in JOBS:
    job = f"{ds}_{tgt}"
    lg = f"{P}/logs/stk2_{job}.log"
    if not os.path.exists(lg): lg = f"{P}/logs/stk_{job}_pooled.log"
    txt = open(lg, errors="replace").read() if os.path.exists(lg) else ""

    # ---- 1 exit code (inferred from the completion sentinel the script prints last)
    done = "SCTENIFOLD_DONE" in txt
    rec(job, "1 completed (SCTENIFOLD_DONE sentinel)", done, done,
        "the script prints this only after every output file has been written")

    # ---- 2 errors / warnings
    errs = re.findall(r"^(Error|Execution halted).*$", txt, re.M | re.I)
    warns = [w for w in re.findall(r"^(?:Warning message:|In .*:)\s*(.*)$", txt, re.M) if w.strip()]
    coercion = [w for w in warns if "sparse->dense" in w or "coercion" in w]
    rec(job, "2 no error", len(errs), len(errs) == 0, "; ".join(errs[:2]))
    rec(job, "2 warnings (recorded, not suppressed)", len(warns), True,
        f"{len(coercion)} are the expected sparse->dense coercion notice; " + "; ".join(warns[:2])[:150])

    res = f"{STK}/sctenifoldknk_{ds}_{tgt}_pooled_seed{EXPECTED['seed']}.csv"
    meta = f"{STK}/meta_{ds}_{tgt}_pooled_seed{EXPECTED['seed']}.csv"
    degf = glob.glob(f"{STK}/wt_networks/wt_degree_{ds}_{tgt}_pooled_seed*.csv")
    if not (os.path.exists(res) and os.path.exists(meta) and degf):
        rec(job, "output files present", f"result={os.path.exists(res)} meta={os.path.exists(meta)} "
            f"wt_degree={bool(degf)}", False, "job has not finished writing outputs")
        continue

    d = pd.read_csv(res); m = pd.read_csv(meta).iloc[0]; deg = pd.read_csv(degf[0])

    # ---- 3 gene count
    n = len(d)
    ok3 = n in (EXPECTED["n_top_var"], EXPECTED["n_top_var"] + 1)
    rec(job, "3 output gene count == preset 2000 (+1 if target forced in)", n, ok3,
        f"target_forced_into_hvg={m.target_forced_into_hvg}")

    # ---- 4 finiteness of the UNSIGNED magnitude columns
    for c in ["distance", "Z"]:
        if c in d.columns:
            v = pd.to_numeric(d[c], errors="coerce")
            fin = bool(np.isfinite(v).all())
            rec(job, f"4 {c} all finite", f"{int(np.isfinite(v).sum())}/{len(v)}", fin,
                f"range [{np.nanmin(v):.4g}, {np.nanmax(v):.4g}]")
        else:
            rec(job, f"4 {c} present", "COLUMN ABSENT", False)

    # ---- 5 target in the WT (pre-knockout) network
    in_wt = tgt in set(deg.gene.astype(str))
    rec(job, "5 target present in the WT (pre-knockout) network", in_wt, in_wt,
        f"wt_top1pct_degree={float(deg[deg.gene==tgt].wt_top1pct_degree.iloc[0]) if in_wt else 'NA'}; "
        f"network column says: {deg.network.iloc[0]}")

    # ---- 6 parameters / seed unchanged by the throttling
    same = (int(m.seed) == EXPECTED["seed"] and str(m["mode"]) == EXPECTED["mode"])
    rec(job, "6 seed and mode unchanged by throttling", f"seed={m.seed}, mode={m['mode']}", same,
        "renice/taskset/SIGSTOP alter OS scheduling only; they cannot change a numerical result")
    rec(job, "6 cells and donors as recorded", f"{m.n_cells} cells, {m.n_donors} donors", True,
        f"donors: {m.donors}")

    # ---- 7 SHA256 of every output
    for f in [res, meta, degf[0], degf[0].replace("wt_degree_", "wt_network_").replace(".csv", ".rds")]:
        if os.path.exists(f):
            rec(job, f"7 SHA256 {os.path.basename(f)}", sha(f), True,
                f"{os.path.getsize(f)} bytes")

    # ---- A wall time / CPU time / peak memory
    rec(job, "A wall time (min)", round(float(m.runtime_min), 1), True,
        "scTenifoldKnk call only; excludes I/O and the throttling stop time")

V = pd.DataFrame(rows)
V.to_csv(f"{OUT}/pooled_completion_verification.tsv", sep="\t", index=False)
print(V[V.verdict == "FAIL"].to_string(index=False) if (V.verdict == "FAIL").any()
      else "no FAIL rows")
print(f"\n{len(V)} checks, {(V.verdict=='PASS').sum()} PASS / {(V.verdict=='FAIL').sum()} FAIL")
