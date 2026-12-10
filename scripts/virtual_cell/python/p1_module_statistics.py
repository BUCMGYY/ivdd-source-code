#!/usr/bin/env python3
"""Corrected P1 statistics from saved scPRINT GRNs; no model inference is rerun.

GNInfer emitted asymmetric, non-negative attention-derived matrices. Preregistered nondirectional
statistics use reciprocal means, S=(D+D.T)/2, on intersected gene universes. Random modules are
matched gene by gene on expression and detection. Seeds are aggregated before testing.
"""
import argparse
import datetime
import glob
import hashlib
import itertools
import json
import math
import os
import warnings

warnings.simplefilter("ignore")
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse, stats

P = "/path/to/user-home/ivdd_pipeline/virtual_cell_integration_20260816"
DEFAULT_OUT = f"{P}/results/P1_scprint"
NET = f"{DEFAULT_OUT}/networks"
SEEDS = (11, 23, 37)
DATASETS = ("GSE165722", "GSE244889")
GROUPS = ("matrix_remodelling", "other_NP")
TOP_FRAC = 0.01
STABLE_FRAC = 0.80


def log(message):
    now = datetime.datetime.now(datetime.timezone.utc)
    print(f"[{now:%H:%M:%S}] {message}", flush=True)


def stable_rng(seed, label):
    digest = hashlib.sha256(f"{seed}|{label}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def bh(values):
    values = np.asarray(values, dtype=float)
    order = np.argsort(values)
    ranked = values[order] * len(values) / np.arange(1, len(values) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    result = np.empty(len(values), dtype=float)
    result[order] = np.minimum(ranked, 1.0)
    return result


def load_network(tag):
    z = np.load(f"{NET}/grn_{tag}.npz", allow_pickle=True)
    matrix = np.asarray(z["network"], dtype=float)
    symbols = [str(x) for x in z["symbols"]]
    if matrix.shape != (len(symbols), len(symbols)) or not np.isfinite(matrix).all():
        raise ValueError(f"invalid network {tag}: {matrix.shape}, symbols={len(symbols)}")
    return matrix, symbols


def reciprocal(matrix):
    if np.nanmin(matrix) < 0:
        raise ValueError("negative GNInfer score encountered; output semantics require re-audit")
    result = (matrix + matrix.T) / 2
    np.fill_diagonal(result, np.nan)
    return result


def aggregate(tags):
    loaded = [(tag, *load_network(tag)) for tag in tags]
    common = sorted(set.intersection(*(set(symbols) for _, _, symbols in loaded)))
    if len(common) < 100:
        raise ValueError(f"common network universe too small: {len(common)}")
    matrices = []
    for _, matrix, symbols in loaded:
        pos = {gene: i for i, gene in enumerate(symbols)}
        idx = [pos[gene] for gene in common]
        matrices.append(reciprocal(matrix[np.ix_(idx, idx)]))
    return np.nanmean(np.stack(matrices), axis=0), common


def within(matrix, genes, pos):
    idx = [pos[g] for g in genes if g in pos]
    if len(idx) < 2:
        return np.nan
    sub = matrix[np.ix_(idx, idx)]
    return float(np.nanmean(sub[np.triu_indices(len(idx), 1)]))


def between(matrix, left, right, pos):
    pairs = sorted({tuple(sorted((a, b))) for a in left for b in right if a != b and a in pos and b in pos})
    if not pairs:
        return np.nan
    return float(np.mean([matrix[pos[a], pos[b]] for a, b in pairs]))


def make_features(adata, mask):
    subset = adata[mask]
    counts = sparse.csr_matrix(subset.layers["counts"])
    norm = sparse.csr_matrix(subset.X)
    return pd.DataFrame(
        {
            "mean_lognorm": np.asarray(norm.mean(0)).ravel(),
            "detection": np.asarray((counts > 0).sum(0)).ravel() / subset.n_obs,
        },
        index=subset.var_names.astype(str),
    )


def matched_modules(features, targets, candidate_genes, n_draws, rng, feature_cols, label):
    target_features = features.reindex(targets)[feature_cols]
    candidates = features.reindex(candidate_genes)[feature_cols].dropna()
    if target_features.isna().any().any():
        missing = target_features.index[target_features.isna().any(1)].tolist()
        raise ValueError(f"{label}: target matching features missing for {missing}")
    mean = candidates.mean()
    sd = candidates.std(ddof=1).replace(0, 1)
    candidate_z = (candidates - mean) / sd
    target_z = (target_features - mean) / sd
    ranked = {}
    for gene in targets:
        distance = np.sqrt(((candidate_z - target_z.loc[gene]) ** 2).sum(1))
        ranked[gene] = distance.sort_values(kind="mergesort")

    modules, assignments = [], []
    for draw in range(n_draws):
        used, chosen = set(), {}
        for gene in rng.permutation(targets):
            ranking = ranked[gene]
            available = ranking[~ranking.index.isin(used)]
            if available.empty:
                raise ValueError(f"{label}: candidate pool exhausted")
            window = min(20, len(available))
            pick = str(rng.choice(available.index[:window]))
            used.add(pick)
            chosen[gene] = pick
            row = {
                "analysis_id": label,
                "draw": draw,
                "target_gene": gene,
                "matched_gene": pick,
                "standardised_distance": float(ranking.loc[pick]),
            }
            for col in feature_cols:
                row[f"target_{col}"] = float(target_features.loc[gene, col])
                row[f"matched_{col}"] = float(candidates.loc[pick, col])
            assignments.append(row)
        modules.append([chosen[gene] for gene in targets])
    return modules, assignments


def evaluate_analysis(analysis_id, dataset, group, role, matrix, genes, features, modules,
                      predeclared_union, n_null, seed, rows, null_rows, draw_rows,
                      comparison_matrix=None, comparison_features=None):
    pos = {gene: i for i, gene in enumerate(genes)}
    core = [gene for gene in modules["CompressionCore20"] if gene in pos]
    coverage = len(core) / len(modules["CompressionCore20"])
    if coverage < 0.80:
        rows.append({"analysis_id": analysis_id, "dataset": dataset, "cell_group": group,
                     "analysis_role": role, "status": "NOT_EVALUABLE_MODULE_COVERAGE",
                     "module": "CompressionCore20", "coverage": coverage})
        return

    if comparison_matrix is None:
        match_features = features.copy()
        feature_cols = ["mean_lognorm", "detection"]
    else:
        match_features = features.join(
            comparison_features.rename(columns={
                "mean_lognorm": "other_mean_lognorm", "detection": "other_detection"
            }), how="inner")
        match_features = match_features.rename(columns={
            "mean_lognorm": "state_mean_lognorm", "detection": "state_detection"
        })
        feature_cols = ["state_mean_lognorm", "state_detection", "other_mean_lognorm", "other_detection"]

    candidate_genes = sorted((set(genes) & set(match_features.index)) - predeclared_union)
    random_modules, assignments = matched_modules(
        match_features, core, candidate_genes, n_null, stable_rng(seed, analysis_id), feature_cols, analysis_id
    )
    draw_rows.extend(assignments)

    tests = [
        ("H1.1", "within_module_coherence", "CompressionCore20", "", modules["CompressionCore20"]),
        ("H1.2", "module_connectivity", "CompressionCore20", "Mechanosensor_YAP_ECM", modules["Mechanosensor_YAP_ECM"]),
        ("H1.3", "module_connectivity", "CompressionCore20", "Matrix_remodelling", modules["Matrix_remodelling"]),
    ]
    for hypothesis, statistic, module, partner, partner_genes in tests:
        if statistic == "within_module_coherence":
            observed_state = within(matrix, core, pos)
            null = np.array([within(matrix, draw, pos) for draw in random_modules])
            observed_other = within(comparison_matrix, core, pos) if comparison_matrix is not None else np.nan
            null_other = np.array([within(comparison_matrix, draw, pos) for draw in random_modules]) \
                if comparison_matrix is not None else None
        else:
            fixed = [gene for gene in partner_genes if gene in pos]
            if len(fixed) / len(partner_genes) < 0.80:
                rows.append({"analysis_id": analysis_id, "dataset": dataset, "cell_group": group,
                             "analysis_role": role, "hypothesis": hypothesis, "statistic": statistic,
                             "module": module, "partner": partner,
                             "status": "NOT_EVALUABLE_PARTNER_COVERAGE"})
                continue
            observed_state = between(matrix, core, fixed, pos)
            null = np.array([between(matrix, draw, fixed, pos) for draw in random_modules])
            observed_other = between(comparison_matrix, core, fixed, pos) \
                if comparison_matrix is not None else np.nan
            null_other = np.array([between(comparison_matrix, draw, fixed, pos) for draw in random_modules]) \
                if comparison_matrix is not None else None

        if comparison_matrix is None:
            observed = observed_state
            values = null
        else:
            observed = observed_state - observed_other
            values = null - null_other
        values = values[np.isfinite(values)]
        null_sd = float(values.std(ddof=1))
        p_value = float((1 + np.sum(values >= observed)) / (len(values) + 1))
        z_score = float((observed - values.mean()) / null_sd) if null_sd else np.nan
        rows.append({
            "analysis_id": analysis_id, "dataset": dataset, "cell_group": group,
            "analysis_role": role, "hypothesis": hypothesis, "statistic": statistic,
            "module": module, "partner": partner, "score_semantics": "reciprocal_mean_unsigned_attention",
            "networks_aggregated": 3 if role.startswith("seed_aggregated") else 1,
            "n_universe": len(genes), "n_module": len(core), "coverage": coverage,
            "observed": observed, "null_mean": float(values.mean()), "null_sd": null_sd,
            "z": z_score, "p_one_sided": p_value, "n_null": len(values), "status": "EVALUATED",
        })
        null_rows.extend({"analysis_id": analysis_id, "hypothesis": hypothesis, "draw": i, "value": float(value)}
                         for i, value in enumerate(values))


def edge_vector(matrix, genes):
    iu = np.triu_indices(len(genes), 1)
    pairs = [tuple(sorted((genes[i], genes[j]))) for i, j in zip(*iu)]
    values = matrix[iu]
    order = sorted(range(len(pairs)), key=lambda i: (-values[i], pairs[i][0], pairs[i][1]))
    k = max(1, math.ceil(TOP_FRAC * len(pairs)))
    return pairs, values, set(pairs[i] for i in order[:k]), k


def stability_row(label, dataset, unit, tagged_networks):
    loaded = [(name, *load_network(tag)) for name, tag in tagged_networks]
    common = sorted(set.intersection(*(set(symbols) for _, _, symbols in loaded)))
    edge_sets, vectors = {}, {}
    pairs_ref = None
    for name, matrix, symbols in loaded:
        pos = {gene: i for i, gene in enumerate(symbols)}
        idx = [pos[gene] for gene in common]
        sym = reciprocal(matrix[np.ix_(idx, idx)])
        pairs, values, selected, k = edge_vector(sym, common)
        pairs_ref = pairs
        edge_sets[name] = selected
        vectors[name] = values
    union = set.union(*edge_sets.values())
    required = math.ceil(STABLE_FRAC * len(edge_sets))
    stable = {edge for edge in union if sum(edge in edges for edges in edge_sets.values()) >= required}
    jaccard = [len(a & b) / len(a | b) for a, b in itertools.combinations(edge_sets.values(), 2)]
    correlations = [stats.spearmanr(a, b).statistic for a, b in itertools.combinations(vectors.values(), 2)]
    return {
        "comparison": label, "dataset": dataset, "resample_unit": unit,
        "n_resamples": len(edge_sets), "n_common_genes": len(common),
        "n_common_pairs": len(pairs_ref), "top_k": k, "stable_required_count": required,
        "n_union_edges": len(union), "n_stable_edges": len(stable),
        "stable_over_union": len(stable) / len(union), "stable_over_topk": len(stable) / k,
        "mean_pairwise_jaccard": float(np.mean(jaccard)), "min_pairwise_jaccard": float(np.min(jaccard)),
        "mean_pairwise_spearman": float(np.mean(correlations)), "min_pairwise_spearman": float(np.min(correlations)),
        "score_semantics": "reciprocal_mean_unsigned_attention",
    }


def cross_dataset_stability():
    tags_a = [f"GSE165722_full-matrix_remodelling_seed{seed}" for seed in SEEDS]
    tags_b = [f"GSE244889_full-matrix_remodelling_seed{seed}" for seed in SEEDS]
    all_loaded = [(tag, *load_network(tag)) for tag in tags_a + tags_b]
    common = sorted(set.intersection(*(set(symbols) for _, _, symbols in all_loaded)))
    by_tag = {}
    for tag, matrix, symbols in all_loaded:
        pos = {gene: i for i, gene in enumerate(symbols)}
        idx = [pos[gene] for gene in common]
        by_tag[tag] = reciprocal(matrix[np.ix_(idx, idx)])
    a = np.nanmean(np.stack([by_tag[tag] for tag in tags_a]), axis=0)
    b = np.nanmean(np.stack([by_tag[tag] for tag in tags_b]), axis=0)
    pairs, va, ea, k = edge_vector(a, common)
    _, vb, eb, _ = edge_vector(b, common)
    shared = ea & eb
    return {
        "comparison": "GSE165722_vs_GSE244889_seed_aggregated", "dataset": "cross_dataset",
        "resample_unit": "dataset_concordance", "n_resamples": 2, "n_common_genes": len(common),
        "n_common_pairs": len(pairs), "top_k": k, "stable_required_count": 2,
        "n_union_edges": len(ea | eb), "n_stable_edges": len(shared),
        "stable_over_union": len(shared) / len(ea | eb), "stable_over_topk": len(shared) / k,
        "mean_pairwise_jaccard": len(shared) / len(ea | eb),
        "min_pairwise_jaccard": len(shared) / len(ea | eb),
        "mean_pairwise_spearman": float(stats.spearmanr(va, vb).statistic),
        "min_pairwise_spearman": float(stats.spearmanr(va, vb).statistic),
        "score_semantics": "reciprocal_mean_unsigned_attention",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default=DEFAULT_OUT)
    parser.add_argument("--n-null", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260816)
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    declared = pd.read_csv(f"{P}/preregistration/PREDECLARED_GENE_SETS.csv")
    modules = {name: sorted(set(group.gene)) for name, group in declared.groupby("set_id")}
    predeclared_union = set(declared.gene)
    rows, null_rows, draw_rows, inventory = [], [], [], []
    adatas, features = {}, {}
    matrices, universes = {}, {}

    for dataset in DATASETS:
        adata = sc.read_h5ad(f"{P}/results/P0_audit/{dataset}_corrected_counts.h5ad")
        adatas[dataset] = adata
        state = adata.obs["matrix_remodelling_state"].astype(bool).values
        for group, mask in (("matrix_remodelling", state), ("other_NP", ~state)):
            features[(dataset, group)] = make_features(adata, mask)
            tags = [f"{dataset}_full-{group}_seed{seed}" for seed in SEEDS]
            matrix, genes = aggregate(tags)
            matrices[(dataset, group)] = matrix
            universes[(dataset, group)] = genes
            for tag in tags:
                raw, symbols = load_network(tag)
                inventory.append({
                    "network_id": tag, "dataset": dataset, "cell_group": group,
                    "seed": int(tag.rsplit("seed", 1)[1]), "n_genes": len(symbols),
                    "n_common_across_seeds": len(genes), "min_score": float(raw.min()),
                    "max_score": float(raw.max()), "max_abs_asymmetry": float(np.max(np.abs(raw - raw.T))),
                    "symmetric_as_emitted": bool(np.allclose(raw, raw.T)),
                })

            evaluate_analysis(
                f"{dataset}_{group}_seed_aggregated", dataset, group,
                "seed_aggregated_primary" if group == "matrix_remodelling" else "seed_aggregated_descriptive",
                matrix, genes, features[(dataset, group)], modules, predeclared_union,
                args.n_null, args.seed, rows, null_rows, draw_rows,
            )
            log(f"{dataset}/{group}: seed-aggregated statistics complete")

        common = sorted(set(universes[(dataset, "matrix_remodelling")]) & set(universes[(dataset, "other_NP")]))
        state_pos = {gene: i for i, gene in enumerate(universes[(dataset, "matrix_remodelling")])}
        other_pos = {gene: i for i, gene in enumerate(universes[(dataset, "other_NP")])}
        state_matrix = matrices[(dataset, "matrix_remodelling")][np.ix_([state_pos[g] for g in common], [state_pos[g] for g in common])]
        other_matrix = matrices[(dataset, "other_NP")][np.ix_([other_pos[g] for g in common], [other_pos[g] for g in common])]
        evaluate_analysis(
            f"{dataset}_state_minus_other_model_sensitivity", dataset, "state_minus_other",
            "family_C_model_level_state_contrast", state_matrix, common,
            features[(dataset, "matrix_remodelling")], modules, predeclared_union,
            args.n_null, args.seed, rows, null_rows, draw_rows,
            comparison_matrix=other_matrix, comparison_features=features[(dataset, "other_NP")],
        )

        state_mask = adata.obs["matrix_remodelling_state"].astype(bool).values
        donors = adata.obs["donor"].astype(str).values
        for path in sorted(glob.glob(f"{NET}/grn_{dataset}_lodo-matrix_remodelling-*_seed11.npz")):
            donor = os.path.basename(path).split("matrix_remodelling-", 1)[1].split("_seed", 1)[0]
            tag = os.path.basename(path)[4:-4]
            matrix, genes = aggregate([tag])
            fold_features = make_features(adata, state_mask & (donors != donor))
            evaluate_analysis(
                f"{dataset}_LODO_plus_cell_resampling_{donor}", dataset, "matrix_remodelling",
                "LODO_plus_cell_resampling_sensitivity", matrix, genes, fold_features,
                modules, predeclared_union, args.n_null, args.seed, rows, null_rows, draw_rows,
            )
        log(f"{dataset}: state contrast and LODO sensitivities complete")

    statistics_df = pd.DataFrame(rows)
    family = ((statistics_df.analysis_role == "seed_aggregated_primary") &
              statistics_df.hypothesis.isin(["H1.1", "H1.2", "H1.3"]) &
              (statistics_df.status == "EVALUATED"))
    statistics_df["multiplicity_family"] = np.where(family, "B", "C_descriptive")
    statistics_df["p_BH_family_B"] = np.nan
    statistics_df.loc[family, "p_BH_family_B"] = bh(statistics_df.loc[family, "p_one_sided"].values)
    statistics_df.to_csv(f"{args.out_dir}/module_network_statistics.csv", index=False)
    pd.DataFrame(null_rows).to_csv(f"{args.out_dir}/random_module_nulls.csv", index=False)
    pd.DataFrame(draw_rows).to_csv(f"{args.out_dir}/random_module_draws.csv.gz", index=False)
    pd.DataFrame(inventory).to_csv(f"{args.out_dir}/network_inventory.csv", index=False)

    lodo = statistics_df[statistics_df.analysis_role == "LODO_plus_cell_resampling_sensitivity"].copy()
    lodo.to_csv(f"{args.out_dir}/lodo_module_statistics.csv", index=False)

    stability = []
    for dataset in DATASETS:
        stability.append(stability_row(
            f"{dataset}_seed_stability", dataset, "seed",
            [(f"seed{seed}", f"{dataset}_full-matrix_remodelling_seed{seed}") for seed in SEEDS],
        ))
        lodo_tags = []
        for path in sorted(glob.glob(f"{NET}/grn_{dataset}_lodo-matrix_remodelling-*_seed11.npz")):
            donor = os.path.basename(path).split("matrix_remodelling-", 1)[1].split("_seed", 1)[0]
            lodo_tags.append((donor, os.path.basename(path)[4:-4]))
        stability.append(stability_row(
            f"{dataset}_LODO_plus_cell_resampling", dataset, "LODO_plus_cell_resampling", lodo_tags,
        ))
    stability.append(cross_dataset_stability())
    pd.DataFrame(stability).to_csv(f"{args.out_dir}/edge_stability_all.csv", index=False)

    required = ["module_network_statistics.csv", "random_module_nulls.csv", "random_module_draws.csv.gz",
                "network_inventory.csv", "lodo_module_statistics.csv", "edge_stability_all.csv"]
    for filename in required:
        path = f"{args.out_dir}/{filename}"
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            raise RuntimeError(f"missing corrected output: {path}")
    log(f"corrected P1 complete: {len(statistics_df)} statistics, {len(null_rows)} null values")
    print(statistics_df[family][["dataset", "hypothesis", "observed", "z", "p_one_sided", "p_BH_family_B"]].to_string(index=False))


if __name__ == "__main__":
    main()
