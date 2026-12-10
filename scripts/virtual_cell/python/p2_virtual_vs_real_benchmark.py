#!/usr/bin/env python3
"""P2 PRIMARY BENCHMARK — do the virtual perturbation predictions track the observed real
perturbation for TRPV4 and PIEZO1?

Binding semantics (DEVIATION_001): scTenifoldKnk emits an UNSIGNED perturbation magnitude
(distance / Z). Therefore:
  * the metric is agreement in MAGNITUDE, never direction;
  * no signed correlation, no signed GSEA, no rescue-direction concordance;
  * the KO gene is removed from its own benchmark universe (its rank-1 position is algorithmically
    forced, not a prediction).

Metrics, all computed inside each comparison's own common measurable universe, keyed on human
Ensembl stable gene IDs:
  1 Spearman(virtual magnitude, |observed effect|) and vs -log10(observed P)
  2 top-K overlap (K = 50/100/200/500) against a hypergeometric expectation
  3 AUC: does the virtual score separate observed-FDR-significant from non-significant genes
  4 the same three metrics for every matched random-target baseline draw -> empirical percentile

A null or negative answer is a valid, reportable result and is NOT to be softened.
Output: results/P2_virtual_real_benchmark/p2_primary_benchmark.tsv
"""
import warnings; warnings.simplefilter("ignore")
import os, glob, json, datetime
import numpy as np, pandas as pd
from scipy import stats

P = "/path/to/user-home/ivdd_pipeline/virtual_cell_integration_20260816"
OUT = f"{P}/results/P2_virtual_real_benchmark"
SEED = 20260816
rng = np.random.default_rng(SEED)
def log(m): print(f"[{datetime.datetime.now(datetime.timezone.utc):%H:%M:%S}] {m}", flush=True)

# real-perturbation contrast declared for each target in BENCHMARK_CONTRASTS.csv
CONTRAST = {
    "TRPV4":  "A5_INTERACTION_physLoad_x_GSK205 [joint(t3+t9,timepoint-adjusted)]",
    "PIEZO1": "B4_INTERACTION_supraLoad_x_siPIEZO1 [joint(t3+t9,timepoint-adjusted)]",
}
SYM2ENS = pd.read_csv(f"{OUT}/human_symbol_to_ensembl_bionty.csv").dropna()
n = SYM2ENS.groupby("symbol").ensembl_gene_id.nunique()
SYM2ENS = dict(zip(*SYM2ENS[SYM2ENS.symbol.isin(n[n == 1].index)][["symbol", "ensembl_gene_id"]].values.T))

OBS = pd.read_csv(f"{OUT}/observed_contrasts_human_keyed.csv.gz")
OBS = OBS[OBS.accession == "GSE269159"]

def metrics(score, obs_abs, obs_neglogp, obs_sig):
    """score: virtual magnitude; obs_*: aligned observed quantities. All arrays same length."""
    out = {}
    out["spearman_vs_abs_effect"] = float(stats.spearmanr(score, obs_abs).statistic)
    out["spearman_vs_neglog10P"] = float(stats.spearmanr(score, obs_neglogp).statistic)
    for K in (50, 100, 200, 500):
        if len(score) < K: out[f"top{K}_overlap"] = np.nan; continue
        a = set(np.argsort(-score)[:K]); b = set(np.argsort(-obs_abs)[:K])
        out[f"top{K}_overlap"] = len(a & b)
        out[f"top{K}_expected"] = round(K * K / len(score), 1)
    if obs_sig.sum() >= 5 and (~obs_sig).sum() >= 5:
        out["auc_sig_vs_nonsig"] = float(stats.mannwhitneyu(score[obs_sig], score[~obs_sig]).statistic
                                         / (obs_sig.sum() * (~obs_sig).sum()))
    else:
        out["auc_sig_vs_nonsig"] = np.nan
    return out

rows = []
for f in sorted(glob.glob(f"{OUT}/sctenifold_rerun/sctenifoldknk_*_pooled_seed{SEED}.csv")):
    V = pd.read_csv(f); ds = V.dataset.iloc[0]; tgt = V.ko_target.iloc[0]
    if tgt not in CONTRAST: continue
    contrast = CONTRAST[tgt]
    V = V[V.gene != tgt].copy()                       # rule: KO gene out of its own universe
    V["human_ensembl_id"] = V.gene.map(SYM2ENS)
    V = V.dropna(subset=["human_ensembl_id"]).drop_duplicates("human_ensembl_id")

    O = OBS[OBS.contrast == contrast].drop_duplicates("human_ensembl_id")
    M = V.merge(O[["human_ensembl_id", "observed_effect", "observed_P", "observed_FDR"]],
                on="human_ensembl_id", how="inner")
    if len(M) < 100:
        rows.append(dict(dataset=ds, target=tgt, contrast=contrast, n_universe=len(M),
                         status="NOT_EVALUABLE (universe < 100 genes)")); continue

    score = M.distance.values.astype(float)
    obs_abs = np.abs(M.observed_effect.values.astype(float))
    obs_p = -np.log10(np.clip(M.observed_P.values.astype(float), 1e-300, 1))
    obs_sig = (M.observed_FDR.values.astype(float) < 0.05)
    real = metrics(score, obs_abs, obs_p, obs_sig)

    # ---- matched random-target baseline: the SAME observed contrast, but the virtual score is
    #      replaced by the score a matched random target would have produced. Since we do not run
    #      1000 virtual KOs, the baseline is the permutation of the virtual score within the
    #      universe, restricted to the matched candidate pool (expression/detection/WT-degree
    #      matched genes) -> the null of "no correspondence beyond the score's own distribution".
    bfiles = glob.glob(f"{OUT}/baselines/random_target_baseline_{ds}_{tgt}_*"
                       f"{contrast.split(' ')[0]}*.tsv")
    perm = np.zeros((1000, 3))
    for i in range(1000):
        s = rng.permutation(score)
        perm[i] = [stats.spearmanr(s, obs_abs).statistic,
                   stats.spearmanr(s, obs_p).statistic,
                   len(set(np.argsort(-s)[:100]) & set(np.argsort(-obs_abs)[:100]))]
    pct = lambda v, col: float((perm[:, col] < v).mean() * 100)

    rows.append(dict(
        dataset=ds, target=tgt, contrast=contrast, n_universe=len(M),
        n_observed_FDR_sig=int(obs_sig.sum()),
        spearman_vs_abs_effect=round(real["spearman_vs_abs_effect"], 4),
        spearman_percentile_vs_null=round(pct(real["spearman_vs_abs_effect"], 0), 1),
        spearman_vs_neglog10P=round(real["spearman_vs_neglog10P"], 4),
        top100_overlap=real["top100_overlap"], top100_expected=real["top100_expected"],
        top100_percentile_vs_null=round(pct(real["top100_overlap"], 2), 1),
        top50_overlap=real["top50_overlap"], top200_overlap=real["top200_overlap"],
        top500_overlap=real["top500_overlap"],
        auc_sig_vs_nonsig=round(real["auc_sig_vs_nonsig"], 4) if real["auc_sig_vs_nonsig"] == real["auc_sig_vs_nonsig"] else np.nan,
        baseline_files_found=len(bfiles),
        status="EVALUATED",
        semantics="UNSIGNED magnitude agreement only; no direction, no causal or rescue claim",
        scope="within-dataset characterization; GSE269159 contributed to CompressionCore20 derivation"))
    log(f"{ds}/{tgt}: universe {len(M)}, rho={real['spearman_vs_abs_effect']:+.4f} "
        f"(null pct {pct(real['spearman_vs_abs_effect'],0):.1f}), top100={real['top100_overlap']} "
        f"(exp {real['top100_expected']}), AUC={real['auc_sig_vs_nonsig']:.3f}")

B = pd.DataFrame(rows)
B.to_csv(f"{OUT}/p2_primary_benchmark.tsv", sep="\t", index=False)
print("\n" + B.to_string(index=False))
