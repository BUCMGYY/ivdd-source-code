#!/usr/bin/env python3
"""Emit corrected canonical P2 files from saved predictions and complete observed vectors.

M1 is unsigned. Pooled profiles are primary; balanced seeds are rank-aggregated within method and
reported as sensitivity; sentinel LODO folds are sensitivity only. The executable null is score
permutation. Matched-target candidate lists do not contain virtual-KO profiles and are therefore
reported as NOT_EVALUABLE_PROFILE_ABSENT, never as completed perturbation baselines.
"""
import datetime
import glob
import json
import math
import os
import warnings

warnings.simplefilter("ignore")
import numpy as np
import pandas as pd
from scipy import stats

P = "/path/to/user-home/ivdd_pipeline/virtual_cell_integration_20260816"
OUT = f"{P}/results/P2_virtual_real_benchmark"
STK = f"{OUT}/sctenifold_rerun"
SEED = 20260816
N_PERM = 1000
KS = (50, 100, 200, 500)

CONTRASTS = [
    dict(target="TRPV4", observed_dataset="GSE269159",
         contrast="A5_INTERACTION_physLoad_x_GSK205 [joint(t3+t9,timepoint-adjusted)]",
         role="primary", evidence="partial pharmacological attenuation; within-dataset characterization"),
    dict(target="TRPV4", observed_dataset="GSE269159",
         contrast="A5_INTERACTION_physLoad_x_GSK205 [t3]", role="timepoint_sensitivity",
         evidence="timepoint sensitivity; within-dataset characterization"),
    dict(target="TRPV4", observed_dataset="GSE269159",
         contrast="A5_INTERACTION_physLoad_x_GSK205 [t9]", role="timepoint_sensitivity",
         evidence="timepoint sensitivity; within-dataset characterization"),
    dict(target="PIEZO1", observed_dataset="GSE269159",
         contrast="B4_INTERACTION_supraLoad_x_siPIEZO1 [joint(t3+t9,timepoint-adjusted)]",
         role="primary", evidence="weak calibration; knockdown only 13-39%"),
    dict(target="PIEZO1", observed_dataset="GSE269159",
         contrast="B4_INTERACTION_supraLoad_x_siPIEZO1 [t3]", role="timepoint_sensitivity",
         evidence="weak calibration; knockdown only 13-39%"),
    dict(target="PIEZO1", observed_dataset="GSE269159",
         contrast="B4_INTERACTION_supraLoad_x_siPIEZO1 [t9]", role="timepoint_sensitivity",
         evidence="weak calibration; knockdown only 13-39%"),
    dict(target="PIEZO1", observed_dataset="GSE216445",
         contrast="shPIEZO1_vs_Lv-Ctrl_under_stretch", role="primary",
         evidence="external stretch-only calibration; no unloaded arm"),
    dict(target="PIEZO1", observed_dataset="GSE269159",
         contrast="B8_INTERACTION_Yoda1_x_siPIEZO1 [joint(t3+t9,timepoint-adjusted)]",
         role="specificity_sensitivity", evidence="specificity challenge; not a positive control"),
]


def log(message):
    now = datetime.datetime.now(datetime.timezone.utc)
    print(f"[{now:%H:%M:%S}] {message}", flush=True)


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
    clipped = np.clip(rho, -0.999999, 0.999999)
    z = np.arctanh(clipped)
    delta = 1.96 / math.sqrt(n - 3)
    return float(np.tanh(z - delta)), float(np.tanh(z + delta))


def empirical_p(null, observed):
    return float((1 + np.sum(null >= observed)) / (len(null) + 1))


def load_predictions(symbol_to_ens):
    raw = []
    for path in sorted(glob.glob(f"{STK}/sctenifoldknk_*.csv")):
        table = pd.read_csv(path)
        dataset, target = table.dataset.iloc[0], table.ko_target.iloc[0]
        table = table[table.gene != target].copy()
        raw.append(pd.DataFrame({
            "model": "M1_scTenifoldKnk", "model_version": "1.0.3",
            "virtual_dataset": dataset, "target": target,
            "run_mode": table["mode"].iloc[0], "seed": str(int(table.seed.iloc[0])),
            "gene_symbol": table.gene.astype(str),
            "human_ensembl_id": table.gene.map(symbol_to_ens),
            "score": table.distance.astype(float),
            "score_semantics": "UNSIGNED Euclidean manifold perturbation distance",
            "status": "EVALUATED",
        }))

    b2 = pd.read_csv(f"{OUT}/baseline_B2_coexpression.csv.gz")
    b2 = b2[b2.status == "OK"].copy()
    raw.append(pd.DataFrame({
        "model": "B2_coexpression", "model_version": "predeclared",
        "virtual_dataset": b2.dataset, "target": b2.target,
        "run_mode": "pooled", "seed": str(SEED), "gene_symbol": b2.gene,
        "human_ensembl_id": b2.gene.map(symbol_to_ens), "score": b2.score,
        "score_semantics": "UNSIGNED absolute Spearman coexpression",
        "status": "EVALUATED",
    }))
    predictions = pd.concat(raw, ignore_index=True).dropna(subset=["human_ensembl_id"])

    # Aggregate donor-balanced profiles by within-profile percentile rank over the common genes.
    aggregates = []
    m1 = predictions[predictions.model == "M1_scTenifoldKnk"]
    for (dataset, target), group in m1[m1.run_mode.str.startswith("balanced")].groupby(
            ["virtual_dataset", "target"]):
        profiles = []
        labels = []
        for (mode, seed), profile in group.groupby(["run_mode", "seed"]):
            profile = profile.drop_duplicates("human_ensembl_id").set_index("human_ensembl_id")
            profiles.append(profile.score.rank(pct=True).rename(f"{mode}|{seed}"))
            labels.append(f"{mode}|{seed}")
        common = pd.concat(profiles, axis=1, join="inner").dropna()
        aggregates.append(pd.DataFrame({
            "model": "M1_scTenifoldKnk", "model_version": "1.0.3",
            "virtual_dataset": dataset, "target": target,
            "run_mode": "balanced_seed_aggregated", "seed": ",".join(labels),
            "gene_symbol": "", "human_ensembl_id": common.index,
            "score": common.mean(axis=1).values,
            "score_semantics": "UNSIGNED mean within-profile percentile rank across balanced runs",
            "status": "EVALUATED",
        }))
    if aggregates:
        predictions = pd.concat([predictions] + aggregates, ignore_index=True)

    status_rows = []
    m2 = pd.read_csv(f"{OUT}/geneformer_scalar_null.csv")
    for row in m2.itertuples():
        status_rows.append(dict(
            model="M2_Geneformer", model_version="existing_export", virtual_dataset="GSE199866_legacy",
            target=row.target, run_mode="scalar_only", seed="NA", gene_symbol="", human_ensembl_id="",
            score=row.observed_scalar_shift, score_semantics="scalar cell-state embedding shift",
            status="SCALAR_ONLY",
        ))
    for target in ("TRPV4", "PIEZO1"):
        status_rows.append(dict(
            model="M4_scGPT_GenKI", model_version="not_available", virtual_dataset="NA", target=target,
            run_mode="NA", seed="NA", gene_symbol="", human_ensembl_id="", score=np.nan,
            score_semantics="no traceable target-specific gene-level export", status="NOT_EVALUABLE",
        ))
        for dataset in ("GSE165722", "GSE244889"):
            status_rows.append(dict(
                model="B1_matched_random_target", model_version="candidate_lists_only",
                virtual_dataset=dataset, target=target, run_mode="NA", seed="NA", gene_symbol="",
                human_ensembl_id="", score=np.nan,
                score_semantics="matched candidates exist but no virtual-KO profiles were generated",
                status="NOT_EVALUABLE_PROFILE_ABSENT",
            ))
    status = pd.DataFrame(status_rows)
    return predictions, status


def profile_roles(predictions):
    rows = []
    for keys, group in predictions.groupby(["model", "virtual_dataset", "target", "run_mode", "seed"]):
        model, dataset, target, mode, seed = keys
        role = "secondary_sensitivity"
        if model == "M1_scTenifoldKnk" and mode == "pooled" and seed == str(SEED):
            role = "primary"
        elif model == "B2_coexpression" and mode == "pooled":
            role = "primary_baseline"
        elif mode == "balanced_seed_aggregated":
            role = "balanced_seed_aggregated_sensitivity"
        elif mode.startswith("lodo:"):
            role = "sentinel_LODO_sensitivity"
        elif mode.startswith("balanced"):
            role = "component_run_not_independently_tested"
        rows.append((*keys, role))
    return pd.DataFrame(rows, columns=["model", "virtual_dataset", "target", "run_mode", "seed", "profile_role"])


def main():
    rng = np.random.default_rng(SEED)
    mapping = pd.read_csv(f"{OUT}/human_symbol_to_ensembl_bionty.csv").dropna()
    unique = mapping.groupby("symbol").ensembl_gene_id.nunique()
    mapping = mapping[mapping.symbol.isin(unique[unique == 1].index)]
    symbol_to_ens = dict(zip(mapping.symbol, mapping.ensembl_gene_id))

    observed = pd.read_csv(f"{OUT}/observed_contrasts_human_keyed.csv.gz")
    observed = observed.rename(columns={"accession": "dataset"})
    observed["evidence_scope"] = np.where(
        observed.dataset == "GSE216445",
        "stretch-only calibration; no unloaded arm; no load-necessity claim",
        "within-dataset characterization; not independent validation",
    )
    observed.to_csv(f"{OUT}/observed_contrasts_all_genes.csv.gz", index=False)

    predictions, status = load_predictions(symbol_to_ens)
    roles = profile_roles(predictions)
    predictions = predictions.merge(
        roles, on=["model", "virtual_dataset", "target", "run_mode", "seed"], how="left")
    pd.concat([predictions, status.assign(profile_role="status_only")], ignore_index=True).to_csv(
        f"{OUT}/predictions_all_models.csv.gz", index=False)

    metrics_rows, topk_rows, null_rows, universe_rows = [], [], [], []
    test_profiles = roles[~roles.profile_role.isin(["component_run_not_independently_tested"])]
    contrast_by_target = {target: [row for row in CONTRASTS if row["target"] == target]
                          for target in ("TRPV4", "PIEZO1")}

    for profile in test_profiles.itertuples(index=False):
        profile_table = predictions[
            (predictions.model == profile.model) &
            (predictions.virtual_dataset == profile.virtual_dataset) &
            (predictions.target == profile.target) &
            (predictions.run_mode == profile.run_mode) &
            (predictions.seed == profile.seed)
        ].drop_duplicates("human_ensembl_id")
        for contrast_info in contrast_by_target[profile.target]:
            obs = observed[
                (observed.dataset == contrast_info["observed_dataset"]) &
                (observed.contrast == contrast_info["contrast"])
            ].drop_duplicates("human_ensembl_id")
            merged = profile_table.merge(obs, on="human_ensembl_id", how="inner", suffixes=("", "_obs"))
            universe_id = (f"{profile.model}|{profile.virtual_dataset}|{profile.target}|{profile.run_mode}|"
                           f"{contrast_info['observed_dataset']}|{contrast_info['contrast']}")
            universe_rows.append(dict(
                universe_id=universe_id, model=profile.model, virtual_dataset=profile.virtual_dataset,
                target=profile.target, run_mode=profile.run_mode,
                observed_dataset=contrast_info["observed_dataset"], contrast=contrast_info["contrast"],
                n_model_genes=profile_table.human_ensembl_id.nunique(),
                n_observed_genes=obs.human_ensembl_id.nunique(), n_common_genes=len(merged),
                universe_definition="intersection of scoreable model genes and measurable real-contrast genes on human Ensembl ID",
            ))
            base = dict(
                model=profile.model, virtual_dataset=profile.virtual_dataset, target=profile.target,
                run_mode=profile.run_mode, seed=profile.seed, profile_role=profile.profile_role,
                observed_dataset=contrast_info["observed_dataset"], contrast=contrast_info["contrast"],
                contrast_role=contrast_info["role"], evidence_scope=contrast_info["evidence"],
                n_universe=len(merged), universe_id=universe_id,
            )
            if len(merged) < 100:
                metrics_rows.append({**base, "status": "NOT_EVALUABLE_UNIVERSE_LT100"})
                continue

            score = merged.score.astype(float).to_numpy()
            statistic = merged.observed_statistic.astype(float).to_numpy()
            use_statistic = np.isfinite(statistic).sum() == len(statistic)
            observed_magnitude = np.abs(statistic if use_statistic else merged.observed_effect.astype(float).to_numpy())
            proxy = "abs(moderated_t)" if use_statistic else "abs(logFC)_proxy_no_moderated_t_available"
            rho = float(stats.spearmanr(score, observed_magnitude).statistic)
            ci_low, ci_high = spearman_ci(rho, len(merged))
            permutations = np.empty(N_PERM)
            perm_topk = {k: np.empty(N_PERM, dtype=int) for k in KS if len(merged) >= k}
            observed_orders = {k: set(np.argsort(-observed_magnitude)[:k]) for k in perm_topk}
            for draw in range(N_PERM):
                permuted = rng.permutation(score)
                permutations[draw] = stats.spearmanr(permuted, observed_magnitude).statistic
                for k in perm_topk:
                    perm_topk[k][draw] = len(set(np.argsort(-permuted)[:k]) & observed_orders[k])
            p_value = empirical_p(permutations, rho)
            significant = merged.observed_FDR.astype(float).to_numpy() < 0.05
            auc = np.nan
            if significant.sum() >= 5 and (~significant).sum() >= 5:
                auc = float(stats.mannwhitneyu(score[significant], score[~significant]).statistic /
                            (significant.sum() * (~significant).sum()))
            primary_family = (profile.profile_role in ("primary", "primary_baseline") and
                              contrast_info["role"] == "primary")
            metrics_rows.append({
                **base, "n_observed_FDR_sig": int(significant.sum()),
                "effect_magnitude_proxy": proxy, "primary_metric": "spearman_unsigned_magnitude",
                "primary_value": rho, "ci_method": "Fisher_z_approximation",
                "ci95_low": ci_low, "ci95_high": ci_high,
                "null_type": "B1_score_permutation_null", "null_n": N_PERM,
                "null_mean": float(permutations.mean()), "null_sd": float(permutations.std(ddof=1)),
                "empirical_p_one_sided": p_value, "p_BH_family_A": np.nan,
                "multiplicity_family": "A" if primary_family else "C_descriptive",
                "auc_sig_vs_nonsig": auc, "status": "EVALUATED",
            })
            null_rows.extend({
                "universe_id": universe_id, "model": profile.model,
                "virtual_dataset": profile.virtual_dataset, "target": profile.target,
                "run_mode": profile.run_mode, "observed_dataset": contrast_info["observed_dataset"],
                "contrast": contrast_info["contrast"], "null_type": "B1_score_permutation_null",
                "draw": draw, "statistic": "spearman_unsigned_magnitude", "value": float(value),
            } for draw, value in enumerate(permutations))
            for k, values in perm_topk.items():
                overlap = len(set(np.argsort(-score)[:k]) & observed_orders[k])
                topk_rows.append({
                    **base, "K": k, "overlap": overlap,
                    "hypergeometric_expected": k * k / len(merged),
                    "permutation_mean": float(values.mean()),
                    "permutation_p2_5": float(np.percentile(values, 2.5)),
                    "permutation_p97_5": float(np.percentile(values, 97.5)),
                    "empirical_p_one_sided": empirical_p(values, overlap),
                    "exceeds_permutation_interval": bool(overlap > np.percentile(values, 97.5)),
                })

    metrics = pd.DataFrame(metrics_rows)
    family = (metrics.status == "EVALUATED") & (metrics.multiplicity_family == "A")
    metrics.loc[family, "p_BH_family_A"] = bh(metrics.loc[family, "empirical_p_one_sided"].values)

    # Explicit status rows keep methods that cannot supply gene-level predictions visible.
    for row in status.itertuples(index=False):
        metrics = pd.concat([metrics, pd.DataFrame([dict(
            model=row.model, virtual_dataset=row.virtual_dataset, target=row.target,
            run_mode=row.run_mode, seed=row.seed, profile_role="status_only",
            observed_dataset="NA", contrast="NA", contrast_role="NA",
            evidence_scope=row.score_semantics, n_universe=0,
            primary_metric="NOT_APPLICABLE", status=row.status,
            multiplicity_family="NOT_APPLICABLE",
        )])], ignore_index=True)

    metrics.to_csv(f"{OUT}/benchmark_primary_metrics.csv", index=False)
    pd.DataFrame(topk_rows).to_csv(f"{OUT}/benchmark_topk.csv", index=False)
    pd.DataFrame(null_rows).to_csv(f"{OUT}/null_distributions.csv.gz", index=False)
    pd.DataFrame(universe_rows).drop_duplicates("universe_id").to_csv(
        f"{OUT}/common_gene_universes.csv", index=False)

    # Fair M1-vs-B2 comparison on the strict three-way intersection: M1, B2 and observed genes.
    common_rows = []
    primary_contrasts = [row for row in CONTRASTS if row["role"] == "primary"]
    for dataset in ("GSE165722", "GSE244889"):
        for info in primary_contrasts:
            target = info["target"]
            m1 = predictions[
                (predictions.model == "M1_scTenifoldKnk") &
                (predictions.virtual_dataset == dataset) & (predictions.target == target) &
                (predictions.run_mode == "pooled") & (predictions.seed == str(SEED))
            ][["human_ensembl_id", "score"]].drop_duplicates("human_ensembl_id").rename(columns={"score": "M1"})
            b2 = predictions[
                (predictions.model == "B2_coexpression") &
                (predictions.virtual_dataset == dataset) & (predictions.target == target) &
                (predictions.run_mode == "pooled")
            ][["human_ensembl_id", "score"]].drop_duplicates("human_ensembl_id").rename(columns={"score": "B2"})
            obs = observed[
                (observed.dataset == info["observed_dataset"]) &
                (observed.contrast == info["contrast"])
            ][["human_ensembl_id", "observed_effect", "observed_statistic"]].drop_duplicates("human_ensembl_id")
            joined = m1.merge(b2, on="human_ensembl_id").merge(obs, on="human_ensembl_id")
            statistic = joined.observed_statistic.to_numpy(dtype=float)
            magnitude = np.abs(statistic if np.isfinite(statistic).all()
                               else joined.observed_effect.to_numpy(dtype=float))
            for model in ("M1", "B2"):
                rho = float(stats.spearmanr(joined[model].to_numpy(dtype=float), magnitude).statistic)
                common_rows.append(dict(
                    virtual_dataset=dataset, target=target, observed_dataset=info["observed_dataset"],
                    contrast=info["contrast"], model=model, n_common_universe=len(joined),
                    spearman=rho, effect_magnitude_proxy=("abs(moderated_t)" if np.isfinite(statistic).all()
                                                         else "abs(logFC)_proxy"),
                ))
    common = pd.DataFrame(common_rows)
    common.to_csv(f"{OUT}/benchmark_M1_vs_B2_common_universe.csv", index=False)

    g216 = observed[(observed.dataset == "GSE216445") &
                    (observed.contrast == "shPIEZO1_vs_Lv-Ctrl_under_stretch")]
    json.dump({
        "accession": "GSE216445", "status": ["TRANSCRIPTOME_WIDE_EVALUATED", "STRETCH_ONLY_NO_UNLOADED_ARM"],
        "n_measured_source_genes": 31699, "n_one_to_one_human_orthologues": int(g216.human_ensembl_id.nunique()),
        "n_FDR_significant": int((g216.observed_FDR < 0.05).sum()),
        "contrast": "shPIEZO1 versus Lv-Ctrl under cyclic stretch",
        "permitted_interpretation": "prediction concordance under stretch only",
        "forbidden_interpretation": ["load necessity", "causality", "independent unloaded-arm validation"],
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }, open(f"{OUT}/GSE216445_status.json", "w"), indent=2)

    primary = metrics[(metrics.multiplicity_family == "A") & (metrics.status == "EVALUATED")]
    log(f"canonical P2 complete: {len(metrics)} metric/status rows, {len(topk_rows)} top-K rows, "
        f"{len(null_rows)} null values")
    print(primary[["model", "virtual_dataset", "target", "observed_dataset", "primary_value",
                   "ci95_low", "ci95_high", "empirical_p_one_sided", "p_BH_family_A"]].to_string(index=False))


if __name__ == "__main__":
    main()
