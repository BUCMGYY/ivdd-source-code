#!/usr/bin/env python3
"""Formal Ensembl one-to-one sensitivity for the signed CompressionCore20 score.

Sensitivity analysis is restricted to the prespecified one-to-one orthologue strategy.
The independent unit for meta-analysis is cohort. Within each cohort, each gene is
z-scored across samples, multiplied by its frozen loading direction, and averaged.
The same DerSimonian-Laird random-effects estimator used by the prior Figure 2D
workflow is retained. An unsigned ssGSEA implementation check is exported only as
a sensitivity analysis because it does not encode the frozen UP/DOWN directions.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(r".")
RETURN = ROOT / "SERVER_TASK_4_P0_RETURN_20260825" / "01_extracted" / "SERVER_TASK4_P0_DELTA_20260825"
LOCAL = ROOT / "SERVER_TASK_4_LOCAL_REVISION_20260825"
OUT = LOCAL / "qa" / "p0_return_independent_recheck" / "formal_orthologue_sensitivity"
OUT.mkdir(parents=True, exist_ok=True)

COHORTS = ["GSE70362", "GSE23130", "GSE15227", "GSE17077", "GSE34095", "GSE147383", "GSE153761"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def hedges_g(a, b):
    """Hedges g and conventional sampling variance; a=degenerate, b=non-degenerate."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    na, nb = len(a), len(b)
    df = na + nb - 2
    if na < 2 or nb < 2 or df <= 0:
        return np.nan, np.nan
    sp = math.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / df)
    if not np.isfinite(sp) or sp <= 0:
        return np.nan, np.nan
    d = (a.mean() - b.mean()) / sp
    j = 1 - 3 / (4 * (na + nb) - 9)
    g = j * d
    vg = j**2 * ((na + nb) / (na * nb) + d**2 / (2 * (na + nb)))
    return g, vg


def dl_meta(effects, variances):
    y = np.asarray(effects, dtype=float)
    v = np.asarray(variances, dtype=float)
    ok = np.isfinite(y) & np.isfinite(v) & (v > 0)
    y, v = y[ok], v[ok]
    k = len(y)
    if k < 2:
        return dict(k=k, pooled_g=np.nan, ci_lo=np.nan, ci_hi=np.nan, p=np.nan, Q=np.nan, I2=np.nan, tau2=np.nan)
    w = 1 / v
    fixed = np.sum(w * y) / np.sum(w)
    q = np.sum(w * (y - fixed) ** 2)
    c = np.sum(w) - np.sum(w**2) / np.sum(w)
    tau2 = max(0.0, (q - (k - 1)) / c) if c > 0 else 0.0
    wr = 1 / (v + tau2)
    pooled = np.sum(wr * y) / np.sum(wr)
    se = math.sqrt(1 / np.sum(wr))
    z = pooled / se
    p = 2 * norm.sf(abs(z))
    i2 = max(0.0, (q - (k - 1)) / q) * 100 if q > 0 else 0.0
    return dict(k=k, pooled_g=pooled, ci_lo=pooled - 1.96 * se, ci_hi=pooled + 1.96 * se,
                p=p, Q=q, I2=i2, tau2=tau2)


def bh(values):
    p = np.asarray(values, dtype=float)
    out = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    vals = p[ok]
    if not len(vals):
        return out
    order = np.argsort(vals)
    ranked = vals[order]
    adj = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    tmp = np.empty(len(vals))
    tmp[order] = np.minimum(adj, 1.0)
    out[ok] = tmp
    return out


core_path = RETURN / "results" / "GSE269159_corrected" / "load_core_signature.csv"
map_path = RETURN / "results" / "orthologue_sensitivity" / "CompressionCore20_orthologue_mapping.tsv"
core = pd.read_csv(core_path)
mapping = pd.read_csv(map_path, sep="\t", dtype=str).fillna("")
core["direction_sign"] = core["direction"].map({"UP": 1.0, "DOWN": -1.0})
if core["direction_sign"].isna().any() or len(core) != 20:
    raise RuntimeError("Frozen core is not a complete 20-gene signed definition")

pig = mapping[(mapping.source_species == "pig") & (mapping.mapping_status == "RETAINED")].copy()
rat = mapping[(mapping.source_species == "rat") & (mapping.mapping_status == "RETAINED")].copy()
pig["orthology_confidence"] = pd.to_numeric(pig["orthology_confidence"], errors="coerce")
rat["orthology_confidence"] = pd.to_numeric(rat["orthology_confidence"], errors="coerce")

core_dir = core.set_index("gene")["direction_sign"].to_dict()


def make_variant(name, rows, rule, status):
    out = []
    for gene, human_id, human_symbol, confidence in rows:
        out.append(dict(variant=name, source_gene=gene, human_ensembl_id=human_id,
                        human_symbol=human_symbol, direction_sign=core_dir[gene],
                        orthology_confidence=confidence, inclusion_rule=rule, status=status))
    return out


geneset_rows = []
geneset_rows += make_variant(
    "legacy_symbol20_reference",
    [(r.gene, "", r.gene, np.nan) for r in core.itertuples()],
    "Original cross-species symbol labels; audit reference only",
    "REFERENCE_NOT_FORMAL_MAPPING",
)
geneset_rows += make_variant(
    "pig_ensembl_one2one_all",
    [(r.gene_symbol, r.human_ensembl_id, r.human_symbol, r.orthology_confidence) for r in pig.itertuples()],
    "Ensembl release 116 pig-to-human ortholog_one2one, regardless confidence flag",
    "FORMAL_PRIMARY_MAPPING",
)
pig_hc = pig[pig.orthology_confidence == 1.0]
geneset_rows += make_variant(
    "pig_ensembl_one2one_conf1",
    [(r.gene_symbol, r.human_ensembl_id, r.human_symbol, r.orthology_confidence) for r in pig_hc.itertuples()],
    "Ensembl release 116 pig-to-human ortholog_one2one with confidence=1",
    "FORMAL_HIGH_CONFIDENCE_SENSITIVITY",
)
rat_by_gene = rat.set_index("gene_symbol")
dual = []
for r in pig_hc.itertuples():
    if r.gene_symbol not in rat_by_gene.index:
        continue
    rr = rat_by_gene.loc[r.gene_symbol]
    if isinstance(rr, pd.DataFrame):
        continue
    if float(rr.orthology_confidence) == 1.0 and rr.human_ensembl_id == r.human_ensembl_id:
        dual.append((r.gene_symbol, r.human_ensembl_id, r.human_symbol, 1.0))
geneset_rows += make_variant(
    "dual_species_concordant_conf1",
    dual,
    "Pig and rat each map one-to-one with confidence=1 to the same human Ensembl ID",
    "FORMAL_CONSERVATIVE_SENSITIVITY",
)
genesets = pd.DataFrame(geneset_rows)
genesets.to_csv(OUT / "formal_one_to_one_genesets.tsv", sep="\t", index=False)

per_sample = []
per_cohort = []
input_manifest = []
variant_names = genesets.variant.drop_duplicates().tolist()

for cohort in COHORTS:
    expr_path = ROOT / "ivdd_pipeline" / "data" / "bulk" / cohort / f"{cohort}_expr_symbol.csv"
    label_path = ROOT / "ivdd_pipeline" / "results" / "labels" / f"{cohort}_labels.csv"
    expr = pd.read_csv(expr_path, index_col=0)
    expr.index = expr.index.astype(str).str.upper()
    if expr.index.duplicated().any():
        expr = expr.groupby(level=0, sort=False).mean()
    labels = pd.read_csv(label_path).set_index("sample")
    samples = [x for x in labels.index if x in expr.columns]
    expr = expr.loc[:, samples]
    labels = labels.loc[samples]
    input_manifest += [
        dict(cohort=cohort, file_role="expression", path=str(expr_path), bytes=expr_path.stat().st_size, sha256=sha256(expr_path)),
        dict(cohort=cohort, file_role="labels", path=str(label_path), bytes=label_path.stat().st_size, sha256=sha256(label_path)),
    ]
    for variant in variant_names:
        gs = genesets[genesets.variant == variant]
        requested = list(gs.human_symbol.str.upper())
        present = [g for g in requested if g in expr.index]
        sign_map = dict(zip(gs.human_symbol.str.upper(), gs.direction_sign))
        if len(present) < 2:
            raise RuntimeError(f"{cohort} {variant}: <2 genes present")
        x = expr.loc[present].astype(float)
        sd = x.std(axis=1, ddof=1).replace(0, np.nan)
        z = x.sub(x.mean(axis=1), axis=0).div(sd, axis=0)
        z = z.loc[sd.notna()]
        present_nonconstant = list(z.index)
        signs = pd.Series({g: sign_map[g] for g in present_nonconstant})
        score = z.mul(signs, axis=0).mean(axis=0)
        for sample, value in score.items():
            per_sample.append(dict(cohort=cohort, sample=sample, group=labels.loc[sample, "group"],
                                   variant=variant, signed_score=value, n_requested=len(requested),
                                   n_present=len(present), n_nonconstant=len(present_nonconstant)))
        a = score[labels.loc[score.index, "group"] == "Degenerate"].values
        b = score[labels.loc[score.index, "group"] == "NonDegenerate"].values
        g, vg = hedges_g(a, b)
        per_cohort.append(dict(variant=variant, cohort=cohort, n_degenerate=len(a), n_nondegenerate=len(b),
                               n_requested=len(requested), n_present=len(present), n_nonconstant=len(present_nonconstant),
                               present_genes=";".join(present_nonconstant), hedges_g=g, var_g=vg,
                               ci_lo=g - 1.96 * math.sqrt(vg), ci_hi=g + 1.96 * math.sqrt(vg)))

per_sample = pd.DataFrame(per_sample)
per_cohort = pd.DataFrame(per_cohort)
pd.DataFrame(input_manifest).to_csv(OUT / "input_manifest.tsv", sep="\t", index=False)
per_sample.to_csv(OUT / "formal_one_to_one_per_sample.csv.gz", index=False, compression="gzip")
per_cohort.to_csv(OUT / "formal_one_to_one_per_cohort.csv", index=False)

meta_rows, loco_rows = [], []
for variant in variant_names:
    sub = per_cohort[per_cohort.variant == variant].copy()
    full = dl_meta(sub.hedges_g, sub.var_g)
    meta_rows.append(dict(variant=variant, dropped="none", **full,
                          min_genes_present=int(sub.n_present.min()), max_genes_present=int(sub.n_present.max())))
    loco_rows.append(dict(variant=variant, dropped="none", **full))
    for cohort in COHORTS:
        keep = sub[sub.cohort != cohort]
        result = dl_meta(keep.hedges_g, keep.var_g)
        loco_rows.append(dict(variant=variant, dropped=cohort, **result))
meta = pd.DataFrame(meta_rows)
meta["p_BH_across_variants"] = bh(meta.p)
loco = pd.DataFrame(loco_rows)
loco["p_BH_within_variant"] = loco.groupby("variant")["p"].transform(bh)
meta.to_csv(OUT / "formal_one_to_one_meta.csv", index=False)
loco.to_csv(OUT / "formal_one_to_one_loco.csv", index=False)

# Exact gseapy 1.3.0 unsigned ssGSEA implementation sensitivity.
try:
    import gseapy as gp
    ss_rows = []
    for cohort in COHORTS:
        expr_path = ROOT / "ivdd_pipeline" / "data" / "bulk" / cohort / f"{cohort}_expr_symbol.csv"
        label_path = ROOT / "ivdd_pipeline" / "results" / "labels" / f"{cohort}_labels.csv"
        expr = pd.read_csv(expr_path, index_col=0)
        expr.index = expr.index.astype(str).str.upper()
        if expr.index.duplicated().any():
            expr = expr.groupby(level=0, sort=False).mean()
        labels = pd.read_csv(label_path).set_index("sample")
        samples = [x for x in labels.index if x in expr.columns]
        expr = expr.loc[:, samples]
        sets = {}
        for variant in variant_names:
            requested = genesets.loc[genesets.variant == variant, "human_symbol"].str.upper().tolist()
            sets[variant] = [g for g in requested if g in expr.index]
        result = gp.ssgsea(data=expr, gene_sets=sets, sample_norm_method="rank", outdir=None,
                           threads=1, min_size=1, permutation_num=0, seed=20260825).res2d
        score = result.pivot(index="Name", columns="Term", values="NES").astype(float)
        for variant in variant_names:
            a = score.loc[labels.index[labels.group == "Degenerate"], variant].values
            b = score.loc[labels.index[labels.group == "NonDegenerate"], variant].values
            g, vg = hedges_g(a, b)
            ss_rows.append(dict(variant=variant, cohort=cohort, hedges_g_unsigned_ssgsea=g, var_g=vg,
                                n_degenerate=len(a), n_nondegenerate=len(b)))
    ss = pd.DataFrame(ss_rows)
    ss_meta = []
    for variant in variant_names:
        z = ss[ss.variant == variant]
        ss_meta.append(dict(variant=variant, **dl_meta(z.hedges_g_unsigned_ssgsea, z.var_g)))
    ss_meta = pd.DataFrame(ss_meta)
    signed = meta[["variant", "pooled_g", "ci_lo", "ci_hi", "p", "I2", "tau2"]].rename(
        columns={c: f"signed_{c}" for c in ["pooled_g", "ci_lo", "ci_hi", "p", "I2", "tau2"]})
    unsigned = ss_meta.rename(columns={c: f"unsigned_ssgsea_{c}" for c in ["pooled_g", "ci_lo", "ci_hi", "p", "I2", "tau2"]})
    signed.merge(unsigned, on="variant", how="left").to_csv(OUT / "formal_one_to_one_implementation_comparison.csv", index=False)
    ss.to_csv(OUT / "unsigned_ssgsea_per_cohort_sensitivity.csv", index=False)
    gseapy_version = gp.__version__
except Exception as exc:
    gseapy_version = f"FAILED: {type(exc).__name__}: {exc}"
    (OUT / "unsigned_ssgsea_failure.txt").write_text(gseapy_version, encoding="utf-8")

environment = {
    "python": sys.version,
    "executable": sys.executable,
    "platform": platform.platform(),
    "pandas": pd.__version__,
    "numpy": np.__version__,
    "scipy": __import__("scipy").__version__,
    "gseapy": gseapy_version,
    "random_seed_for_ssgsea": 20260825,
    "primary_score": "within-cohort gene z-score x frozen direction, mean across available mapped genes",
    "meta_model": "DerSimonian-Laird random effects; normal 95% CI; cohort is independent unit",
}
(OUT / "environment.json").write_text(json.dumps(environment, indent=2, ensure_ascii=False), encoding="utf-8")

print(meta.to_string(index=False))
print(f"Wrote formal sensitivity outputs to {OUT}")
