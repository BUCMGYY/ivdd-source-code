#!/usr/bin/env python3
"""Lightweight SERVER TASK 4 delta post-processing.

This script reads only saved P2 tables and frozen module membership. It does not call any
scPRINT, scTenifoldKnk, MD or STAR code and never writes to the canonical result directory.
The outputs are sensitivity/secondary summaries; canonical P1/P2 values are not replaced.
"""
from pathlib import Path
import re

import numpy as np
import pandas as pd

from scipy import stats


DELTA = Path(__file__).resolve().parents[2]
IV = Path("/path/to/user-home/ivdd_pipeline")
CANON = IV / "virtual_cell_integration_20260816" / "results/P2_virtual_real_benchmark"
OUT = DELTA / "results/P2_virtual_real_benchmark"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 20260824
N_PERM = 1000
KS = (50, 100, 200, 500)
EXCLUDE_RE = re.compile(r"^(?:MT-|RPL|RPS)", re.IGNORECASE)


def bh(values):
    values = np.asarray(values, dtype=float)
    order = np.argsort(values)
    ranked = values[order] * len(values) / np.arange(1, len(values) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    result = np.empty(len(values), dtype=float)
    result[order] = np.minimum(ranked, 1.0)
    return result


def spearman_ci(rho, n):
    if not np.isfinite(rho) or n <= 3:
        return np.nan, np.nan
    z = np.arctanh(np.clip(rho, -0.999999, 0.999999))
    delta = 1.96 / np.sqrt(n - 3)
    return float(np.tanh(z - delta)), float(np.tanh(z + delta))


def empirical_p(null, observed):
    return float((1 + np.sum(null >= observed)) / (len(null) + 1))


def average_precision(labels, scores):
    """Average precision without adding a new ML dependency."""
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    positives = int(labels.sum())
    if positives == 0:
        return np.nan, "NOT_EVALUABLE_NO_POSITIVES"
    if positives == len(labels):
        return np.nan, "NOT_EVALUABLE_NO_NEGATIVES"
    order = np.argsort(-scores, kind="mergesort")
    ranked = labels[order]
    cumulative = np.cumsum(ranked)
    precision = cumulative / np.arange(1, len(ranked) + 1)
    return float(precision[ranked == 1].sum() / positives), "EVALUATED"


def norm_seed(value):
    text = str(value)
    return text[:-2] if text.endswith(".0") else text


def symbol_column(table):
    left = table.get("gene_symbol", pd.Series("", index=table.index)).fillna("").astype(str)
    right = table.get("human_symbol", pd.Series("", index=table.index)).fillna("").astype(str)
    return left.where(left.str.strip().ne(""), right).str.upper()


def magnitude_column(table):
    statistic = pd.to_numeric(table["observed_statistic"], errors="coerce")
    if statistic.notna().all():
        return np.abs(statistic.to_numpy(dtype=float)), "abs(moderated_t)"
    return np.abs(pd.to_numeric(table["observed_effect"], errors="coerce").to_numpy(dtype=float)), "abs(logFC)"


def profile_join(predictions, observed, universes, row):
    profile = predictions[
        (predictions.model == row.model)
        & (predictions.virtual_dataset == row.virtual_dataset)
        & (predictions.target == row.target)
        & (predictions.run_mode == row.run_mode)
        & (predictions.seed.map(norm_seed) == norm_seed(row.seed))
    ].copy()
    profile = profile.drop_duplicates("human_ensembl_id")
    real = observed[
        (observed.dataset == row.observed_dataset)
        & (observed.contrast == row.contrast)
    ].copy().drop_duplicates("human_ensembl_id")
    joined = profile.merge(real, on="human_ensembl_id", how="inner", suffixes=("", "_obs"))
    universe = universes[
        (universes.model == row.model)
        & (universes.virtual_dataset == row.virtual_dataset)
        & (universes.target == row.target)
        & (universes.run_mode == row.run_mode)
        & (universes.observed_dataset == row.observed_dataset)
        & (universes.contrast == row.contrast)
    ]
    if len(universe) != 1:
        raise ValueError(f"expected one canonical universe, got {len(universe)} for {row.universe_id}")
    if len(joined) != int(universe.iloc[0].n_common_genes):
        raise ValueError(f"canonical universe mismatch for {row.universe_id}: {len(joined)}")
    joined["symbol_for_filter"] = symbol_column(joined)
    joined["exclude_MT_RPL_RPS"] = joined.symbol_for_filter.map(lambda x: bool(EXCLUDE_RE.match(x)))
    return joined, universe.iloc[0]


def filtered_family_a(predictions, observed, universes, metrics):
    family = metrics[(metrics.status == "EVALUATED") & (metrics.multiplicity_family == "A")].copy()
    if len(family) != 12:
        raise ValueError(f"expected 12 canonical Family-A rows, got {len(family)}")
    rng = np.random.default_rng(SEED)
    rows = []
    for row in family.itertuples(index=False):
        joined, universe = profile_join(predictions, observed, universes, row)
        filtered = joined[~joined.exclude_MT_RPL_RPS].copy()
        score = pd.to_numeric(filtered.score, errors="coerce").to_numpy(dtype=float)
        magnitude, proxy = magnitude_column(filtered)
        finite = np.isfinite(score) & np.isfinite(magnitude)
        score = score[finite]
        magnitude = magnitude[finite]
        score_rank = pd.Series(score).rank(method="average").to_numpy(dtype=float)
        observed_rank = pd.Series(magnitude).rank(method="average").to_numpy(dtype=float)
        rho = float(np.corrcoef(score_rank, observed_rank)[0, 1])
        null = np.empty(N_PERM, dtype=float)
        for draw in range(N_PERM):
            null[draw] = np.corrcoef(rng.permutation(score_rank), observed_rank)[0, 1]
        labels = (pd.to_numeric(filtered.observed_FDR, errors="coerce").to_numpy(dtype=float) < 0.05)[finite]
        auprc, auprc_status = average_precision(labels, score)
        ci_low, ci_high = spearman_ci(rho, len(score))
        rows.append({
            **row._asdict(),
            "sensitivity": "exclude_MT_RPL_RPS",
            "canonical_n_universe": int(universe.n_common_genes),
            "n_universe_filtered": len(score),
            "n_genes_removed": int(len(joined) - len(score)),
            "n_observed_FDR_sig_filtered": int(labels.sum()),
            "effect_magnitude_proxy_sensitivity": proxy,
            "primary_value_sensitivity": rho,
            "ci95_low_sensitivity": ci_low,
            "ci95_high_sensitivity": ci_high,
            "null_type_sensitivity": "score_permutation_on_filtered_universe",
            "null_n_sensitivity": N_PERM,
            "empirical_p_one_sided_sensitivity": empirical_p(null, rho),
            "p_BH_family_A_filtered": np.nan,
            "auprc": auprc,
            "auprc_status": auprc_status,
            "canonical_primary_value": row.primary_value,
            "canonical_p_BH_family_A": row.p_BH_family_A,
        })
    result = pd.DataFrame(rows)
    result["p_BH_family_A_filtered"] = bh(result.empirical_p_one_sided_sensitivity)
    result.to_csv(OUT / "family_a_excluding_MT_RPL_RPS.csv", index=False)
    result[[
        "model", "virtual_dataset", "target", "observed_dataset", "contrast",
        "n_universe_filtered", "n_genes_removed", "primary_value_sensitivity",
        "empirical_p_one_sided_sensitivity", "p_BH_family_A_filtered",
        "n_observed_FDR_sig_filtered", "auprc", "auprc_status",
    ]].to_csv(OUT / "p2_auprc_by_profile.csv", index=False)
    return result


def module_summary(predictions, observed, universes, family):
    core = pd.read_csv(IV / "results/load_core_signature.csv")["gene"].astype(str).str.upper().tolist()
    subcore = ["IL11", "HES1", "NHSL1", "NOS1AP", "FAM89B", "TGFB1", "MTFMT"]
    modules = {
        "CompressionCore20": (core, str(IV / "results/load_core_signature.csv")),
        "InflammationIndependentSubcore7": (subcore, str(IV / "results/load_core_inflammation.md")),
    }
    membership = []
    for name, (genes, source) in modules.items():
        for gene in genes:
            membership.append({"module": name, "gene_symbol": gene, "source_path": source})
    pd.DataFrame(membership).to_csv(OUT / "secondary_module_membership.tsv", sep="\t", index=False)

    rows = []
    for row in family.itertuples(index=False):
        joined, universe = profile_join(predictions, observed, universes, row)
        joined["module_symbol"] = symbol_column(joined)
        for name, (genes, source) in modules.items():
            part = joined[joined.module_symbol.isin(genes)].copy()
            fdr = pd.to_numeric(part.observed_FDR, errors="coerce")
            effect = pd.to_numeric(part.observed_effect, errors="coerce")
            statistic = pd.to_numeric(part.observed_statistic, errors="coerce")
            rows.append({
                "module": name,
                "module_source": source,
                "model": row.model,
                "virtual_dataset": row.virtual_dataset,
                "target": row.target,
                "observed_dataset": row.observed_dataset,
                "contrast": row.contrast,
                "contrast_role": row.contrast_role,
                "n_module_genes_frozen": len(genes),
                "n_module_genes_in_common_universe": len(part),
                "n_module_genes_observed_FDR_sig": int((fdr < 0.05).sum()),
                "module_FDR_positive_fraction": float((fdr < 0.05).mean()) if len(part) else np.nan,
                "mean_observed_effect": float(effect.mean()) if len(part) else np.nan,
                "mean_abs_observed_effect": float(effect.abs().mean()) if len(part) else np.nan,
                "mean_abs_observed_statistic": float(statistic.abs().mean()) if statistic.notna().any() else np.nan,
                "mean_model_score": float(pd.to_numeric(part.score, errors="coerce").mean()) if len(part) else np.nan,
                "status": "EVALUATED_DESCRIPTIVE" if len(part) else "NOT_EVALUABLE_NO_MODULE_GENES",
                "interpretation": "secondary module summary; no standalone inferential claim",
            })
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "secondary_module_summary.csv", index=False)
    return result


def family_c_topk(topk):
    result = topk[
        (topk.model == "M1_scTenifoldKnk")
        & (topk.run_mode == "pooled")
        & (topk.profile_role == "primary")
        & (topk.contrast_role == "primary")
    ].copy()
    if len(result) != 24:
        raise ValueError(f"expected 24 pooled M1 primary top-K rows, got {len(result)}")
    result["p_BH_family_C"] = bh(result.empirical_p_one_sided.to_numpy(dtype=float))
    result["multiplicity_family_delta"] = "C"
    result["claim_status"] = "EXPLORATORY_LOCAL_OVERLAP_NOT_REPLICATED"
    result["interpretation"] = (
        "local top-K overlap is exploratory and not a replicated transcriptome-wide result; "
        "no causal or validation claim"
    )
    result.to_csv(OUT / "family_c_pooled_m1_topk.csv", index=False)
    return result


def write_summary(filtered, modules, topk):
    n_auprc_eval = int((filtered.auprc_status == "EVALUATED").sum())
    n_auprc_no_pos = int((filtered.auprc_status == "NOT_EVALUABLE_NO_POSITIVES").sum())
    n_topk_bh = int((topk.p_BH_family_C < 0.05).sum())
    local = topk[
        (topk.target == "TRPV4") & (topk.virtual_dataset == "GSE165722")
    ].sort_values("K")
    local_lines = "; ".join(
        f"K={int(row.K)} overlap={int(row.overlap)} p={row.empirical_p_one_sided:.6g} "
        f"BH_C={row.p_BH_family_C:.6g}"
        for row in local.itertuples()
    )
    text = f"""# SERVER TASK 4 delta post-processing

This is a lightweight sensitivity supplement. It reads the saved canonical P2 tables and frozen
module membership only. It does not rerun scPRINT, scTenifoldKnk, membrane MD or bovine STAR, and it
does not overwrite any canonical P1/P2 file.

## Filtered Family-A sensitivity

The 12 canonical Family-A rows were recomputed after excluding symbols beginning with `MT-`, `RPL`
or `RPS`. The independent BH correction is in `family_a_excluding_MT_RPL_RPS.csv` under the new
column `p_BH_family_A_filtered`. The original canonical values are retained beside each row for
audit and are unchanged.

## AUPRC

Gene-level AUPRC uses observed `FDR < 0.05` as the positive label and the existing unsigned prediction
score as the ranking score. Evaluated rows: {n_auprc_eval}; rows with no observed positives:
{n_auprc_no_pos} (`NOT_EVALUABLE_NO_POSITIVES`). AUPRC is a secondary ranking diagnostic, not an
independent validation result.

## Secondary modules

`secondary_module_summary.csv` reports descriptive summaries for the exact frozen CompressionCore20
and the exact seven-gene inflammation-independent subcore. It does not rerun network inference and
does not add a new primary hypothesis test.

## Family-C pooled M1 top-K

The 24 pooled M1 primary top-K rows received an independent Family-C BH correction. Rows below 0.05
after this exploratory correction: {n_topk_bh}. The GSE165722/TRPV4 local overlap audit is:
{local_lines}

This is a local exploratory overlap only and was not replicated as a transcriptome-wide result by the
second virtual dataset. It must not be described as validation or causal evidence.

## H2.1 boundary

Because matched random-target virtual perturbation profiles were not generated, preregistered H2.1
was not directly evaluated. The delta compares the executed score-permutation null and the B2
coexpression baseline only. A score permutation is not a matched-random-target baseline.
"""
    (OUT / "P2_DELTA_SENSITIVITY_SUMMARY.md").write_text(text, encoding="utf-8")


def main():
    predictions = pd.read_csv(CANON / "predictions_all_models.csv.gz", compression="infer", low_memory=False)
    observed = pd.read_csv(CANON / "observed_contrasts_all_genes.csv.gz", compression="infer", low_memory=False)
    universes = pd.read_csv(CANON / "common_gene_universes.csv", low_memory=False)
    metrics = pd.read_csv(CANON / "benchmark_primary_metrics.csv", low_memory=False)
    topk = pd.read_csv(CANON / "benchmark_topk.csv", low_memory=False)
    filtered = filtered_family_a(predictions, observed, universes, metrics)
    family = metrics[(metrics.status == "EVALUATED") & (metrics.multiplicity_family == "A")].copy()
    modules = module_summary(predictions, observed, universes, family)
    family_c = family_c_topk(topk)
    write_summary(filtered, modules, family_c)
    print(
        "LIGHTWEIGHT_P2_DELTA_DONE "
        f"family_a={len(filtered)} modules={len(modules)} family_c_topk={len(family_c)} "
        f"seed={SEED} no_canonical_outputs_written=True"
    )


if __name__ == "__main__":
    main()
