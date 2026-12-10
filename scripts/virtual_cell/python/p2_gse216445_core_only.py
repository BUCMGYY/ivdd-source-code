#!/usr/bin/env python3
"""P2 — GSE216445 is formally restricted to SECONDARY_CORE_ONLY.

Status assigned (binding, written into every output):
    SECONDARY_CORE_ONLY
    NOT_EVALUABLE_FOR_TRANSCRIPTOME_WIDE_BENCHMARK

Reason: after one-to-one orthologue mapping the common universe is 17 core genes. That is far too
small to support a transcriptome-wide statement.

FORBIDDEN on these 17 genes (enforced by simply never computing them here):
  transcriptome-wide correlation; top-50/100/200 overlap; ROC / PR; equal-weight comparison with
  GSE269159; random-target performance ranking.

PERMITTED and produced here:
  the direction table for the 17 measurable core genes; how many changed; how many moved in the
  predeclared direction; and the explicit limitation that the design has no unloaded arm.
"""
import warnings; warnings.simplefilter("ignore")
import datetime, json
import pandas as pd

IV = "/path/to/user-home/ivdd_pipeline"
P = f"{IV}/virtual_cell_integration_20260816"
OUT = f"{P}/results/P2_virtual_real_benchmark"
STATUS = ["SECONDARY_CORE_ONLY", "NOT_EVALUABLE_FOR_TRANSCRIPTOME_WIDE_BENCHMARK"]

obs = pd.read_csv(f"{OUT}/observed_contrasts_human_keyed.csv.gz")
g = obs[obs.accession == "GSE216445"].copy()
src = pd.read_csv(f"{IV}/results/GSE269159_corrected/GSE216445_core_genes_changed_vs_rescued.csv")
src["SYM"] = src.gene.astype(str).str.upper()
g = g.merge(src[["SYM", "frozen_direction", "changed_by_PIEZO1_KD",
                 "moved_opposite_to_frozen_direction", "interpretation"]],
            left_on=g.human_symbol.astype(str).str.upper(), right_on="SYM", how="left")

g["observed_direction"] = ["UP" if e > 0 else ("DOWN" if e < 0 else "FLAT") for e in g.observed_effect]
g["matches_frozen_direction"] = g.observed_direction == g.frozen_direction
g["status"] = " / ".join(STATUS)
g["design_limitation"] = ("shPIEZO1 vs Lv-Ctrl under cyclic stretch only; there is NO unloaded arm, so "
                          "this supports 'PIEZO1-dependent-under-stretch' and nothing broader")
cols = ["accession", "contrast", "human_ensembl_id", "human_symbol", "source_ensembl_id",
        "source_symbol", "homology_type", "homology_confidence", "mapping_source", "mapping_release",
        "mapping_date", "observed_effect", "observed_P", "observed_FDR", "observed_direction",
        "frozen_direction", "matches_frozen_direction", "changed_by_PIEZO1_KD",
        "moved_opposite_to_frozen_direction", "interpretation", "status", "design_limitation"]
g[cols].to_csv(f"{OUT}/GSE216445_core_direction_table.tsv", sep="\t", index=False)

changed = int(g.changed_by_PIEZO1_KD.fillna(False).astype(bool).sum())
agree = int(g.matches_frozen_direction.fillna(False).sum())
fdr_sig = int((g.observed_FDR < 0.05).sum())
summary = dict(
    accession="GSE216445", status=STATUS,
    n_measurable_core_genes=int(g.human_ensembl_id.nunique()),
    n_changed_by_PIEZO1_knockdown=changed,
    n_FDR_significant=fdr_sig,
    n_matching_predeclared_direction=agree,
    forbidden_analyses=["transcriptome-wide correlation", "top-50/100/200 overlap", "ROC", "PR",
                        "equal-weight comparison with GSE269159", "random-target performance ranking"],
    permitted_outputs=["direction table for the measurable core genes", "count changed",
                       "count matching the predeclared direction", "explicit no-unloaded-arm limitation"],
    design_limitation="no unloaded arm; supports 'PIEZO1-dependent-under-stretch' only",
    primary_transcriptome_wide_calibration="GSE269159, 12,366 one-to-one orthologue genes, and even "
        "that remains WITHIN-DATASET characterization, not independent validation",
    generated_utc=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
json.dump(summary, open(f"{OUT}/GSE216445_status.json", "w"), indent=2)

print(json.dumps({k: v for k, v in summary.items() if not isinstance(v, list)}, indent=2))
print()
print(g[["human_symbol","observed_effect","observed_FDR","observed_direction",
         "frozen_direction","matches_frozen_direction"]].to_string(index=False))
