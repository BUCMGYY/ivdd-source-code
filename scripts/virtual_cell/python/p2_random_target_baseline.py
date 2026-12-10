#!/usr/bin/env python3
"""P2 step 3 — matched random-target baseline (B1), built per the standing requirement.

Baseline targets are drawn FROM EACH COMPARISON'S OWN common measurable universe and matched to the
real target on, in order of availability:
    (a) scRNA expression level (mean log-normalised expression in the frozen NP state),
    (b) detection fraction in the same cells,
    (c) membership of the scTenifoldKnk network (the re-run network on corrected data),
    (d) network degree, when a network is available.
PIEZO1, TRPV4 and every predeclared target are excluded from the candidate pool.

Everything is keyed on human Ensembl stable gene IDs. Outputs:
  gene_matching_features_<DS>.tsv, random_target_baseline_<contrast>_<target>.tsv,
  random_target_baseline_QA.tsv
"""
import warnings; warnings.simplefilter("ignore")
import os, sys, json, glob, datetime
import numpy as np, pandas as pd, scanpy as sc
from scipy import sparse

P = "/path/to/user-home/ivdd_pipeline/virtual_cell_integration_20260816"
OUT = f"{P}/results/P2_virtual_real_benchmark"
BASE = f"{OUT}/baselines"; os.makedirs(BASE, exist_ok=True)
SEED = 20260816
N_DRAWS = 1000
PREDECLARED = {"PIEZO1", "TRPV4", "YAP1", "WWTR1"}
def log(m): print(f"[{datetime.datetime.now(datetime.timezone.utc):%H:%M:%S}] {m}", flush=True)

# ---------------------------------------------------------------- human symbol -> Ensembl ID
def human_symbol_map():
    """Human symbol -> Ensembl gene ID, taken from the bionty reference already installed for scPRINT
    (single authoritative table; symbols are only ever used to LOOK UP an ID, never as a join key)."""
    import subprocess
    cache = f"{OUT}/human_symbol_to_ensembl_bionty.csv"
    if not os.path.exists(cache):
        # lamindb prints a connection banner on stdout, so the table is written to a file, not piped
        subprocess.run(["/path/to/user-home/miniconda3/envs/scprint164/bin/python", "-c",
            "import bionty as bt;bt.Gene.filter(organism__ontology_id='NCBITaxon:9606')"
            f".df()[['symbol','ensembl_gene_id']].to_csv('{cache}',index=False)"],
            capture_output=True, text=True, timeout=900)
    d = pd.read_csv(cache)
    d = d.dropna().drop_duplicates("symbol")
    # a symbol claimed by several Ensembl IDs is ambiguous -> dropped, never arbitrated
    n = d.groupby("symbol").ensembl_gene_id.nunique()
    d = d[d.symbol.isin(n[n == 1].index)]
    return dict(zip(d.symbol, d.ensembl_gene_id))

log("loading human symbol -> Ensembl reference (bionty)")
SYM2ENS = human_symbol_map()
log(f"  {len(SYM2ENS)} unambiguous human symbols")

# ---------------------------------------------------------------- per-dataset matching features
feat = {}
for DS in ["GSE165722", "GSE244889"]:
    A = sc.read_h5ad(f"{P}/results/P0_audit/{DS}_corrected_counts.h5ad")
    ins = A.obs["matrix_remodelling_state"].astype(bool).values
    S = A[ins]
    Xn = sparse.csr_matrix(S.X)                       # log-normalised
    Xc = sparse.csr_matrix(S.layers["counts"])
    n = S.n_obs
    d = pd.DataFrame(dict(
        symbol=S.var_names,
        mean_lognorm=np.asarray(Xn.mean(0)).ravel(),
        detection_fraction=np.asarray((Xc > 0).sum(0)).ravel() / n,
        mean_raw_count=np.asarray(Xc.mean(0)).ravel()))
    d["human_ensembl_id"] = d.symbol.map(SYM2ENS)
    dropped = int(d.human_ensembl_id.isna().sum())
    d = d.dropna(subset=["human_ensembl_id"]).drop_duplicates("human_ensembl_id")
    d["dataset"] = DS; d["n_state_cells"] = n
    feat[DS] = d
    d.to_csv(f"{BASE}/gene_matching_features_{DS}.tsv", sep="\t", index=False)
    log(f"{DS}: {len(d)} genes with an unambiguous human Ensembl ID "
        f"({dropped} symbols dropped), {n} state cells")

# ---------------------------------------------------------------- network features, if available
def wt_network_features(DS, target):
    """WT (PRE-knockout) network membership and degree from the pooled primary run.

    Binding: degree must come from the WT network built BEFORE the virtual knockout — never from the
    post-KO perturbed network, and never chosen with reference to the observed GSE269159 result."""
    f = glob.glob(f"{OUT}/sctenifold_rerun/wt_networks/wt_degree_{DS}_{target}_pooled_seed*.csv")
    if not f:
        return None, "WT network not yet available (pooled primary run still running)"
    d = pd.read_csv(sorted(f)[0])
    return (d.set_index("gene")[["wt_weighted_degree", "wt_top1pct_degree"]],
            f"WT pre-knockout network from {os.path.basename(sorted(f)[0])}")

# ---------------------------------------------------------------- draw matched baselines
OBS = pd.read_csv(f"{OUT}/observed_contrasts_human_keyed.csv.gz")
roles = pd.read_csv(f"{OUT}/p2_target_roles.tsv", sep="\t")
PRIMARY = roles[roles.role.str.startswith("PRIMARY")][["target", "human_ensembl_id"]]
qa = []
rng_global = np.random.default_rng(SEED)

for _, tr in PRIMARY.iterrows():
    target, tens = tr.target, tr.human_ensembl_id
    for DS in feat:
        F = feat[DS]
        if tens not in set(F.human_ensembl_id):
            qa.append(dict(target=target, dataset=DS, contrast="ALL", status="NOT_EVALUABLE",
                           note="target has no matching feature row in this dataset"))
            continue
        wt, wt_note = wt_network_features(DS, target)
        for (acc, contrast), sub in OBS.groupby(["accession", "contrast"]):
            universe = set(sub.human_ensembl_id)
            cand = F[F.human_ensembl_id.isin(universe)].copy()
            # exclusion: the target itself and every predeclared target
            excl = {SYM2ENS.get(s) for s in PREDECLARED} | {tens}
            cand = cand[~cand.human_ensembl_id.isin(excl)]
            if tens not in universe or len(cand) < 50:
                qa.append(dict(target=target, dataset=DS, contrast=contrast, status="SKIPPED",
                               note=f"target in universe: {tens in universe}; candidates {len(cand)}"))
                continue
            t = F[F.human_ensembl_id == tens].iloc[0]
            # ---- graded matching. Every level that has to be relaxed is reported, never dropped
            #      silently. Order: universe -> expression -> detection -> WT membership -> WT degree.
            levels, relaxed = [], []
            cand["_level"] = 1                                     # (1) common measurable universe
            levels.append("1 common measurable universe")
            for c in ["mean_lognorm", "detection_fraction"]:
                sd = cand[c].std() or 1.0
                cand[f"z_{c}"] = (cand[c] - t[c]) / sd
            cand["match_distance"] = np.sqrt(cand.z_mean_lognorm**2 + cand.z_detection_fraction**2)
            levels += ["2 expression (mean log-normalised)", "3 detection fraction"]

            if wt is not None:
                cand["in_wt_network"] = cand.symbol.isin(set(wt.index))
                t_in = str(t.symbol) in set(wt.index)
                sub_net = cand[cand.in_wt_network == t_in]
                if len(sub_net) >= 50:
                    cand = sub_net.copy(); levels.append(f"4 WT network membership (target in: {t_in})")
                else:
                    relaxed.append(f"4 WT network membership (only {len(sub_net)} candidates)")
                    cand["in_wt_network"] = cand.symbol.isin(set(wt.index))
                # (5) WT degree, matched only among genes that are in the network
                cand["wt_top1pct_degree"] = cand.symbol.map(wt.wt_top1pct_degree)
                cand["wt_weighted_degree"] = cand.symbol.map(wt.wt_weighted_degree)
                if t_in and cand.wt_top1pct_degree.notna().sum() >= 50:
                    td = float(wt.loc[str(t.symbol), "wt_top1pct_degree"])
                    sd = cand.wt_top1pct_degree.std() or 1.0
                    cand["z_degree"] = (cand.wt_top1pct_degree - td) / sd
                    cand["match_distance"] = np.sqrt(cand.match_distance**2 + cand.z_degree.fillna(9)**2)
                    levels.append("5 WT network degree (top-1% degree, pre-knockout)")
                else:
                    relaxed.append("5 WT network degree (target not in network or too few scored candidates)")
                net_status = wt_note
            else:
                cand["in_wt_network"] = np.nan
                cand["wt_top1pct_degree"] = np.nan; cand["wt_weighted_degree"] = np.nan
                relaxed += ["4 WT network membership", "5 WT network degree"]
                net_status = wt_note

            pool = cand.nsmallest(min(len(cand), max(N_DRAWS * 3, 300)), "match_distance")
            k = min(N_DRAWS, len(pool))
            draw = pool.sample(n=k, random_state=int(rng_global.integers(1e9)))
            draw = draw.assign(real_target=target, real_target_ensembl=tens, dataset=DS,
                               accession=acc, contrast=contrast, seed=SEED,
                               matched_levels_applied="; ".join(levels),
                               matched_levels_relaxed="; ".join(relaxed) if relaxed else "none",
                               degree_source="WT (pre-knockout) network only",
                               network_status=net_status)
            draw.to_csv(f"{BASE}/random_target_baseline_{DS}_{target}_"
                        f"{contrast.replace(' ', '_').replace('/', '-')[:60]}.tsv", sep="\t", index=False)
            qa.append(dict(target=target, dataset=DS, contrast=contrast, status="OK",
                           n_drawn=k, n_candidates=len(cand),
                           levels_applied="; ".join(levels),
                           levels_relaxed="; ".join(relaxed) if relaxed else "none",
                           note=net_status))

pd.DataFrame(qa).to_csv(f"{BASE}/random_target_baseline_QA.tsv", sep="\t", index=False)
log(f"baseline QA rows: {len(qa)}; OK={sum(q['status']=='OK' for q in qa)}")
print(pd.DataFrame(qa).status.value_counts().to_string())
