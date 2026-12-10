"""Per-cohort disease/control labelling rules (curated from GEO metadata)."""
import numpy as np
import pandas as pd

ROMAN = {"I": 1, "II": 2, "III": 3, "IV": 4, "V": 5}

# disc-tissue cohorts usable for the degenerate-vs-non diagnostic model
BULK_COHORTS = ["GSE70362", "GSE23130", "GSE15227", "GSE17077",
                "GSE34095", "GSE147383", "GSE153761"]
DISCOVERY = "GSE70362"   # largest -> train/discovery


def _grade(s):
    s = str(s).split(":")[-1].strip().upper()
    if "-" in s:
        a, b = s.split("-")
        return (ROMAN.get(a.strip(), np.nan) + ROMAN.get(b.strip(), np.nan)) / 2
    return ROMAN.get(s, np.nan)


def _find(meta, kw):
    m = meta.astype(str)
    for c in meta.columns:
        if m[c].str.contains(kw, case=False, na=False).any():
            return c
    return None


def label(acc, meta):
    """Return (group Series in {Degenerate,NonDegenerate}, tissue Series)."""
    g = pd.Series(index=meta.index, dtype=object)
    if acc == "GSE70362":
        col = _find(meta, "thompson")
        grade = meta[col].map(_grade)
        g[:] = np.where(grade >= 4, "Degenerate", "NonDegenerate")
    elif acc == "GSE23130":
        col = _find(meta, "tissue_grade")
        grade = meta[col].map(_grade)
        g[:] = np.where(grade >= 4, "Degenerate", "NonDegenerate")
    elif acc == "GSE15227":
        col = _find(meta, "grade:")
        grade = meta[col].map(_grade)
        g[:] = np.where(grade >= 4, "Degenerate", "NonDegenerate")
    elif acc == "GSE17077":
        col = _find(meta, "senescent")
        v = meta[col].astype(str).str.split(":").str[-1].str.strip().str.lower()
        g[:] = np.where(v.str.startswith("non"), "NonDegenerate", "Degenerate")
    elif acc == "GSE34095":
        v = meta["source"].astype(str).str.lower()
        g[:] = np.where(v.str.contains("non-degenerative"), "NonDegenerate", "Degenerate")
    elif acc == "GSE147383":
        col = _find(meta, "tissue type")
        v = meta[col].astype(str).str.lower()
        g[:] = np.where(v.str.contains("non-degenerated"), "NonDegenerate", "Degenerate")
    elif acc == "GSE153761":
        col = _find(meta, "diagnosis")
        v = meta[col].astype(str).str.lower()
        g[:] = np.where(v.str.contains("healthy"), "NonDegenerate", "Degenerate")
    else:
        raise ValueError(f"no labeller for {acc}")

    # tissue
    tcol = _find(meta, "nucleus") or _find(meta, "annulus") or _find(meta, "tissue")
    if tcol:
        t = meta[tcol].astype(str)
        tis = np.where(t.str.contains("ucleus", na=False), "NP",
              np.where(t.str.contains("nnulus", na=False), "AF",
              np.where(t.str.contains("ndplate", na=False), "EP", "disc")))
    else:
        tis = np.repeat("disc", len(meta))
    return g, pd.Series(tis, index=meta.index)
