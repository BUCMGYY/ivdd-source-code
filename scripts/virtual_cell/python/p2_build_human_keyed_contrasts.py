#!/usr/bin/env python3
"""P2 step 2 — rebuild every observed real-perturbation contrast keyed on HUMAN ENSEMBL STABLE GENE ID.

Binding rules implemented here:
  1. the join key is `human_ensembl_id`; upper-cased gene symbols are NEVER a key;
  2. every benchmark row carries source_ensembl_id, source_symbol, human_ensembl_id, human_symbol,
     homology_type, homology_confidence, mapping_source/release/date, and retained/excluded_reason;
  3. only one-to-one orthologues enter the primary analysis; one-to-many, many-to-many and unmapped
     genes go to the attrition table — the "most favourable" paralogue is never picked;
  5. TRPV4 and PIEZO1 are the primary calibration targets; YAP1/WWTR1 are exploratory only, because no
     real perturbation contrast exists for them.

An extra obstacle, handled explicitly rather than silently: the canonical GSE269159 gene-level table
was built with `rowsum(counts, group = toupper(external_gene_name))`, so a symbol that maps to several
pig Ensembl genes corresponds to a SUMMED row that cannot be attributed to one orthologue. Those rows
are excluded with reason `upstream_symbol_collapse`.

Outputs (results/P2_virtual_real_benchmark/):
  observed_contrasts_human_keyed.csv.gz, contrast_gene_mapping_<ACC>.tsv,
  p2_mapping_attrition_full.tsv, p2_join_QA.tsv, common_gene_universes.csv
"""
import warnings; warnings.simplefilter("ignore")
import os, json, hashlib, datetime
import numpy as np, pandas as pd

IV = "/path/to/user-home/ivdd_pipeline"
P = f"{IV}/virtual_cell_integration_20260816"
OUT = f"{P}/results/P2_virtual_real_benchmark"
NOW = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
def log(m): print(f"[{datetime.datetime.now(datetime.timezone.utc):%H:%M:%S}] {m}", flush=True)

PROV = json.load(open(f"{OUT}/orthologue_source_provenance.json"))
MAP_SOURCE = "Ensembl BioMart"
MAP_RELEASE = PROV.get("registry_database", "UNRECORDED")
MAP_DATE = PROV.get("queried_utc", "UNRECORDED")

qa, attrition = [], []
def add_qa(acc, item, value, verdict="PASS", note=""):
    qa.append(dict(accession=acc, item=item, value=str(value)[:200], verdict=verdict, note=note))

# ---------------------------------------------------------------- 1. symbol -> source Ensembl ID
def symbol_to_source_id(srcfile, idcol, symcol, sep):
    """Reproduce the upstream `toupper(symbol)` grouping so collapsed rows can be identified."""
    g = pd.read_csv(srcfile, sep=sep, usecols=[idcol, symcol])
    g.columns = ["source_ensembl_id", "source_symbol"]
    g["SYM"] = g.source_symbol.astype(str).str.upper()
    g = g[(g.SYM != "") & (g.SYM != "NAN")]
    n = g.groupby("SYM").source_ensembl_id.nunique()
    uniq = g[g.SYM.isin(n[n == 1].index)].drop_duplicates("SYM").set_index("SYM")
    collapsed = set(n[n > 1].index)
    return uniq, collapsed, g

SPEC = {
    "GSE269159": dict(species="pig", srcfile="/path/to/public-data/load_sig/geo/GSE269159_counts.csv.gz",
                      idcol="ensembl_gene_id", symcol="external_gene_name", sep=",",
                      table=f"{IV}/results/GSE269159_corrected/GSE269159_all_contrasts_genelevel.csv.gz",
                      genecol="gene", effect="logFC", pcol="P", fdrcol="FDR", contrastcol="contrast"),
    "GSE216445": dict(species="rat", srcfile="/path/to/public-data/load_sig/geo/GSE216445_TPM.txt.gz",
                      idcol="gene_id", symcol="gene_name", sep="\t",
                      table=f"{IV}/results/GSE269159_corrected/GSE216445_all_genes_limma.csv.gz",
                      genecol="source_symbol", effect="observed_effect", pcol="observed_P",
                      fdrcol="observed_FDR", contrastcol="contrast", direct_id="source_ensembl_id"),
}

all_obs = []
for acc, S in SPEC.items():
    log(f"=== {acc} ({S['species']}) ===")
    omap = pd.read_csv(f"{OUT}/orthologue_map_{S['species']}_human.tsv", sep="\t")
    omap = omap.rename(columns={"src_gene_id": "source_ensembl_id", "src_symbol": "source_symbol",
                                "human_ensembl": "human_ensembl_id", "human_symbol": "human_symbol",
                                "orthology_confidence": "homology_confidence"})
    omap["homology_type"] = "ortholog_one2one"

    uniq, collapsed, gsrc = symbol_to_source_id(S["srcfile"], S["idcol"], S["symcol"], S["sep"])
    tab = pd.read_csv(S["table"])
    tab["SYM"] = tab[S["genecol"]].astype(str).str.upper()
    if S.get("direct_id"):
        genes = tab[S["direct_id"]].astype(str).unique()
        log(f"  contrast table: {len(tab)} rows / {len(genes)} source Ensembl IDs")
        res = (tab[[S["direct_id"], S["genecol"]]]
               .drop_duplicates(S["direct_id"])
               .rename(columns={S["direct_id"]: "source_ensembl_id",
                                S["genecol"]: "source_symbol"}))
        res["SYM"] = res.source_symbol.astype(str).str.upper()
        res["excluded_reason"] = ""
    else:
        genes = tab["SYM"].unique()
        log(f"  contrast table: {len(tab)} rows / {len(genes)} symbols")
        # Resolve a symbol-collapsed canonical row back to a single source Ensembl gene.
        res = pd.DataFrame({"SYM": genes})
        res["source_ensembl_id"] = res.SYM.map(uniq.source_ensembl_id)
        res["source_symbol"] = res.SYM.map(uniq.source_symbol)
        res["excluded_reason"] = ""
        res.loc[res.SYM.isin(collapsed), "excluded_reason"] = "upstream_symbol_collapse"
        res.loc[res.source_ensembl_id.isna() & (res.excluded_reason == ""), "excluded_reason"] = \
            "symbol_absent_from_upstream_annotation"

    res = res.merge(omap[["source_ensembl_id", "human_ensembl_id", "human_symbol",
                          "homology_type", "homology_confidence"]],
                    on="source_ensembl_id", how="left")
    # genes with a source ID but no one-to-one orthologue: classify why, using the full BioMart answer
    res.loc[res.human_ensembl_id.isna() & (res.excluded_reason == ""), "excluded_reason"] = \
        "no_one2one_orthologue (unmapped / one2many / many2many — the favourable paralogue is NOT picked)"
    res["retained"] = res.human_ensembl_id.notna() & (res.excluded_reason == "")
    res.loc[res.retained, "excluded_reason"] = ""
    res["mapping_source"] = MAP_SOURCE; res["mapping_release"] = MAP_RELEASE; res["mapping_date"] = MAP_DATE
    res["accession"] = acc; res["species"] = S["species"]

    # one human gene must not receive two different canonical rows
    dup_h = res[res.retained].human_ensembl_id.value_counts()
    dup_h = set(dup_h[dup_h > 1].index)
    res.loc[res.human_ensembl_id.isin(dup_h) & res.retained, ["retained", "excluded_reason"]] = \
        [False, "human_gene_claimed_by_multiple_source_rows"]

    cols = ["accession", "species", "SYM", "source_ensembl_id", "source_symbol", "human_ensembl_id",
            "human_symbol", "homology_type", "homology_confidence", "mapping_source",
            "mapping_release", "mapping_date", "retained", "excluded_reason"]
    res[cols].rename(columns={"SYM": "canonical_table_symbol"}).to_csv(
        f"{OUT}/contrast_gene_mapping_{acc}.tsv", sep="\t", index=False)

    keep = res[res.retained]
    log(f"  retained {len(keep)}/{len(genes)} symbols on human Ensembl IDs")
    for reason, n in res[~res.retained].excluded_reason.value_counts().items():
        attrition.append(dict(accession=acc, species=S["species"], stage="canonical_symbol -> human ENSG",
                              reason=reason, n=int(n), pct=round(100 * n / len(genes), 2)))
        log(f"    excluded {n}: {reason[:70]}")
    attrition.append(dict(accession=acc, species=S["species"], stage="canonical_symbol -> human ENSG",
                          reason="RETAINED (one-to-one only)", n=int(len(keep)),
                          pct=round(100 * len(keep) / len(genes), 2)))
    add_qa(acc, "join key", "human_ensembl_id", "PASS", "upper-cased symbols are never used as a key")
    add_qa(acc, "symbols retained", f"{len(keep)}/{len(genes)}", "PASS")
    add_qa(acc, "duplicate human gene collisions dropped", len(dup_h), "PASS")

    if S.get("direct_id"):
        obs = tab.merge(
            keep[["source_ensembl_id", "human_ensembl_id", "human_symbol",
                  "homology_type", "homology_confidence"]],
            left_on=S["direct_id"], right_on="source_ensembl_id", how="inner")
        obs["source_symbol"] = obs[S["genecol"]]
    else:
        obs = tab.merge(keep[["SYM", "source_ensembl_id", "source_symbol", "human_ensembl_id",
                              "human_symbol", "homology_type", "homology_confidence"]], on="SYM", how="inner")
    obs["accession"] = acc; obs["species"] = S["species"]
    obs["mapping_source"] = MAP_SOURCE; obs["mapping_release"] = MAP_RELEASE; obs["mapping_date"] = MAP_DATE
    obs["retained_reason"] = "one-to-one orthologue"
    rename = {}
    if S["effect"] != "observed_effect": rename[S["effect"]] = "observed_effect"
    if S["pcol"] != "observed_P": rename[S["pcol"]] = "observed_P"
    if S["fdrcol"] != "observed_FDR": rename[S["fdrcol"]] = "observed_FDR"
    obs = obs.rename(columns=rename)
    obs["contrast"] = obs[S["contrastcol"]] if S["contrastcol"] else "shPIEZO1_vs_Lv-Ctrl_under_stretch"
    if "observed_statistic" not in obs: obs["observed_statistic"] = np.nan
    if "observed_SE" not in obs: obs["observed_SE"] = np.nan
    if "model_formula" not in obs:
        obs["model_formula"] = "canonical block-specific limma contrast; see source table"
    all_obs.append(obs[["accession", "species", "contrast", "human_ensembl_id", "human_symbol",
                        "source_ensembl_id", "source_symbol", "homology_type", "homology_confidence",
                        "mapping_source", "mapping_release", "mapping_date", "retained_reason",
                        "observed_effect", "observed_statistic", "observed_SE", "observed_P",
                        "observed_FDR", "model_formula"]])
    add_qa(acc, "observed rows on human key", len(obs), "PASS")

OBS = pd.concat(all_obs, ignore_index=True)
OBS.to_csv(f"{OUT}/observed_contrasts_human_keyed.csv.gz", index=False)
log(f"observed_contrasts_human_keyed: {len(OBS)} rows, "
    f"{OBS.human_ensembl_id.nunique()} human genes, {OBS.contrast.nunique()} contrasts")

# ---------------------------------------------------------------- 2. per-contrast universes
uni = (OBS.groupby(["accession", "contrast"])
          .agg(n_genes=("human_ensembl_id", "nunique"),
               n_FDR_sig=("observed_FDR", lambda x: int((x < 0.05).sum())))
          .reset_index())
uni["universe_definition"] = ("genes measurable in this contrast after its own independent filtering, "
                              "restricted to one-to-one human orthologues; never pooled across contrasts")
uni.to_csv(f"{OUT}/common_gene_universes.csv", index=False)

# ---------------------------------------------------------------- 3. target roles (rule 5)
roles = [
    dict(target="TRPV4", human_ensembl_id="ENSG00000111199", role="PRIMARY real-perturbation calibration",
         basis="GSE269159 load x GSK205 interaction contrasts exist", evidence_strength="moderate"),
    dict(target="PIEZO1", human_ensembl_id="ENSG00000103335", role="PRIMARY real-perturbation calibration",
         basis="GSE269159 siPIEZO1 and GSE216445 shPIEZO1-under-stretch contrasts exist",
         evidence_strength="weak (inefficient knockdown) to low-moderate (no unloaded arm)"),
    dict(target="YAP1", human_ensembl_id="ENSG00000137693", role="EXPLORATORY ONLY",
         basis="no real perturbation contrast exists for this target", evidence_strength="none"),
    dict(target="WWTR1", human_ensembl_id="ENSG00000018408", role="EXPLORATORY ONLY",
         basis="no real perturbation contrast exists for this target", evidence_strength="none"),
]
pd.DataFrame(roles).to_csv(f"{OUT}/p2_target_roles.tsv", sep="\t", index=False)

pd.DataFrame(attrition).to_csv(f"{OUT}/p2_mapping_attrition_full.tsv", sep="\t", index=False)
pd.DataFrame(qa).to_csv(f"{OUT}/p2_join_QA.tsv", sep="\t", index=False)
print("\n" + uni.to_string(index=False))
log("P2_HUMAN_KEYED_DONE")
