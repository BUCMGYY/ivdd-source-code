"""
§4.2 WGCNA 共表达网络(Python 精简实现, 无需 R/PyWGCNA)。
在 GSE70362(n=48) 上: 软阈选择 -> 邻接 -> TOM -> 层次聚类模块 ->
模块特征基因(ME) 与"退变"性状相关 -> 找退变相关且力学基因富集的模块。
"""
import os, sys
import numpy as np, pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from scipy import stats
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "./ivdd_pipeline/genesets")
sys.path.insert(0, "./ivdd_pipeline/scripts")
from mechano_genesets import MECHANO_79, MECHANOSENSOR_PANEL
import cohorts as C
ROOT = "./ivdd_pipeline"; RES = f"{ROOT}/results"; FIG = f"{ROOT}/figures"
MECH = set(MECHANO_79) | set(MECHANOSENSOR_PANEL)
NGENE = 2000


def soft_threshold(corr, powers=range(1, 13)):
    res = []
    for b in powers:
        adj = np.abs(corr) ** b
        k = adj.sum(1) - 1
        # scale-free fit R^2
        hist, edges = np.histogram(k, bins=20)
        centers = (edges[:-1] + edges[1:]) / 2
        mask = hist > 0
        if mask.sum() < 4:
            res.append((b, 0, k.mean())); continue
        x = np.log10(centers[mask]); yv = np.log10(hist[mask] / hist.sum())
        r = np.corrcoef(x, yv)[0, 1]
        res.append((b, r ** 2 * (-1 if np.polyfit(x, yv, 1)[0] > 0 else 1), k.mean()))
    df = pd.DataFrame(res, columns=["power", "sf_R2", "mean_k"])
    ok = df[df.sf_R2 >= 0.80]
    beta = int(ok.power.iloc[0]) if len(ok) else int(df.loc[df.sf_R2.idxmax(), "power"])
    return beta, df


def TOM(adj):
    L = adj @ adj
    k = adj.sum(1)
    kmin = np.minimum.outer(k, k)
    tom = (L + adj) / (kmin + 1 - adj)
    np.fill_diagonal(tom, 1.0)
    return tom


def main():
    acc = "GSE70362"
    d = f"{ROOT}/data/bulk/{acc}"
    expr = pd.read_csv(f"{d}/{acc}_expr_symbol.csv", index_col=0)
    meta = pd.read_csv(f"{d}/{acc}_meta.csv", index_col=0)
    expr = expr[[c for c in meta.index if c in expr.columns]]
    grp, tis = C.label(acc, meta)
    trait = (grp.loc[expr.columns] == "Degenerate").astype(int).values

    # top variable genes
    v = expr.var(1).sort_values(ascending=False)
    genes = v.head(NGENE).index.tolist()
    X = expr.loc[genes].T.values                     # samples x genes
    X = (X - X.mean(0)) / (X.std(0) + 1e-9)
    corr = np.corrcoef(X.T)                          # genes x genes
    corr = np.nan_to_num(corr)

    beta, sft = soft_threshold(corr)
    sft.to_csv(f"{RES}/wgcna_softthreshold.csv", index=False)
    print(f"[WGCNA] soft-threshold beta={beta}  (scale-free R2 table saved)")

    adj = np.abs(corr) ** beta
    tom = TOM(adj)
    diss = 1 - tom
    np.fill_diagonal(diss, 0)
    dvec = squareform(diss, checks=False)
    # Ward 连接 + 剪切成多个平衡模块(快, 稳定)
    Zw = linkage(dvec, method="ward")
    labels = fcluster(Zw, t=14, criterion="maxclust")
    print(f"[WGCNA] ward 模块数(剪切前): {len(np.unique(labels))}")
    modules = {}
    for m in np.unique(labels):
        gg = [genes[i] for i in np.where(labels == m)[0]]
        if len(gg) >= 30:
            modules[f"M{m}"] = gg
    print(f"[WGCNA] modules(>=30 genes): {len(modules)}  sizes={{ {', '.join(f'{k}:{len(v)}' for k,v in modules.items())} }}")

    # module eigengene = PC1, correlate with trait
    rows = []
    for name, gg in modules.items():
        sub = expr.loc[gg].T.values
        sub = (sub - sub.mean(0)) / (sub.std(0) + 1e-9)
        u, s, vt = np.linalg.svd(sub - sub.mean(0), full_matrices=False)
        me = u[:, 0]
        if np.corrcoef(me, sub.mean(1))[0, 1] < 0:
            me = -me
        r, p = stats.pearsonr(me, trait)
        nov = len(set(gg) & MECH)
        # hypergeometric enrichment of mechano genes
        M, n, N = len(genes), len(set(genes) & MECH), len(gg)
        enr_p = stats.hypergeom.sf(nov - 1, M, n, N) if nov > 0 else 1
        rows.append(dict(module=name, size=len(gg), trait_r=round(r, 3), trait_p=round(p, 4),
                         mech_genes=nov, mech_enrich_p=round(enr_p, 4)))
    mt = pd.DataFrame(rows).sort_values("trait_p")
    mt.to_csv(f"{RES}/wgcna_module_trait.csv", index=False)
    print("\n[WGCNA] 模块-性状(退变) 关系 + 力学基因富集:")
    print(mt.to_string(index=False))

    # 输出退变最相关模块的基因(与力学交集)
    best = mt.iloc[0]["module"]
    hub = sorted(set(modules[best]) & MECH)
    pd.Series(modules[best], name="gene").to_csv(f"{RES}/wgcna_{best}_genes.csv", index=False)
    print(f"\n[WGCNA] 退变最相关模块 {best}: {mt.iloc[0]['size']} 基因, 力学交集({len(hub)}): {hub}")

    # 图: 模块-性状热图 + 软阈
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    ax[0].plot(sft.power, sft.sf_R2, "o-"); ax[0].axhline(0.8, color="r", ls="--")
    ax[0].axvline(beta, color="g", ls=":"); ax[0].set_xlabel("soft power β"); ax[0].set_ylabel("scale-free R²")
    ax[0].set_title(f"软阈选择 (β={beta})")
    mm = mt.set_index("module")[["trait_r"]]
    ax[1].barh(mm.index, mm.trait_r.values, color=["crimson" if x > 0 else "steelblue" for x in mm.trait_r])
    ax[1].axvline(0, color="k", lw=.6); ax[1].set_title("模块特征基因-退变 相关(r)"); ax[1].set_xlabel("Pearson r")
    plt.tight_layout(); plt.savefig(f"{FIG}/wgcna_modules.png", dpi=150)
    print(f"\n输出: results/wgcna_module_trait.csv, wgcna_{best}_genes.csv, wgcna_softthreshold.csv; figures/wgcna_modules.png")


if __name__ == "__main__":
    main()
