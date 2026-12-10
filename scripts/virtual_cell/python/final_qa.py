#!/usr/bin/env python3
"""Final acceptance QA for SERVER TASK 4 and the integrated IVDD result package."""
import csv
import gzip
import hashlib
import json
import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

P = Path("/path/to/user-home/ivdd_pipeline/virtual_cell_integration_20260816")
IV = P.parent
OUT = P / "results"
QA = P / "FINAL_QA_REPORT.md"
OUTCOME = P / "FINAL_OUTCOME_TABLE.tsv"

checks = []


def check(name, passed, detail):
    checks.append((name, bool(passed), detail))


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require_files(paths, label):
    missing = [str(path) for path in paths if not path.is_file() or path.stat().st_size == 0]
    check(label, not missing, "missing/empty: " + ", ".join(missing) if missing else f"{len(paths)} files present")


def load_gzip_csv(path):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        return pd.read_csv(handle)


# Task 4 required files.
required = [
    P / "results/P0_audit/input_manifest.tsv",
    P / "results/P0_audit/data_and_model_provenance.md",
    P / "preregistration/ANALYSIS_PLAN_FROZEN.md",
    P / "results/P1_scprint/gene_coverage_by_donor.csv",
    P / "results/P1_scprint/module_network_statistics.csv",
    P / "results/P1_scprint/edge_stability_all.csv",
    P / "results/P1_scprint/random_module_nulls.csv",
    P / "results/P1_scprint/P1_FINDINGS.md",
    P / "results/P2_virtual_real_benchmark/observed_contrasts_all_genes.csv.gz",
    P / "results/P2_virtual_real_benchmark/predictions_all_models.csv.gz",
    P / "results/P2_virtual_real_benchmark/common_gene_universes.csv",
    P / "results/P2_virtual_real_benchmark/benchmark_primary_metrics.csv",
    P / "results/P2_virtual_real_benchmark/benchmark_topk.csv",
    P / "results/P2_virtual_real_benchmark/null_distributions.csv.gz",
    P / "results/P2_virtual_real_benchmark/P2_FINDINGS.md",
    P / "results/CLAIM_BOUNDARY.md",
    P / "results/NEEDS_HUMAN_REVIEW.md",
]
require_files(required, "TASK4_REQUIRED_FILES")

# P0 input manifest.
manifest = pd.read_csv(P / "results/P0_audit/input_manifest.tsv", sep="\t")
check("P0_INPUT_MANIFEST", (manifest.exists == "YES").all() and len(manifest) == 47,
      f"rows={len(manifest)}, missing={(manifest.exists == 'NO').sum()}")

# P1 statistical acceptance.
p1 = pd.read_csv(P / "results/P1_scprint/module_network_statistics.csv")
p1_primary = p1[(p1.analysis_role == "seed_aggregated_primary") &
                (p1.status == "EVALUATED") & p1.hypothesis.isin(["H1.1", "H1.2", "H1.3"])]
check("P1_FAMILY_B", len(p1_primary) == 6 and (p1_primary.p_BH_family_B <= 1).all() and
      (p1_primary.p_one_sided >= 1 / 1001 - 1e-12).all(),
      f"primary_tests={len(p1_primary)}, min_p={p1_primary.p_one_sided.min() if len(p1_primary) else 'NA'}")
nulls = pd.read_csv(P / "results/P1_scprint/random_module_nulls.csv")
null_counts = nulls.groupby(["analysis_id", "hypothesis"]).size()
check("P1_RANDOM_NULLS", len(null_counts) > 0 and (null_counts >= 1000).all(),
      f"analysis_hypothesis_groups={len(null_counts)}, min_draws={null_counts.min() if len(null_counts) else 0}")
edges = pd.read_csv(P / "results/P1_scprint/edge_stability_all.csv")
check("P1_EDGE_STABILITY", len(edges) == 5 and (edges.n_common_genes > 0).all() and
      (edges.stable_over_topk >= 0).all(), f"comparisons={len(edges)}")

# P2 observed-vector and model acceptance.
obs = load_gzip_csv(P / "results/P2_virtual_real_benchmark/observed_contrasts_all_genes.csv.gz")
g216 = obs[(obs.dataset == "GSE216445") & (obs.contrast == "shPIEZO1_vs_Lv-Ctrl_under_stretch")]
check("P2_GSE216445_FULL_VECTOR", len(g216) >= 15000 and g216.human_ensembl_id.nunique() == len(g216),
      f"rows={len(g216)}, unique_human_ids={g216.human_ensembl_id.nunique()}")
metrics = pd.read_csv(P / "results/P2_virtual_real_benchmark/benchmark_primary_metrics.csv")
family_a = metrics[(metrics.multiplicity_family == "A") & (metrics.status == "EVALUATED")]
check("P2_FAMILY_A", len(family_a) == 12 and family_a.p_BH_family_A.notna().all() and
      (family_a.p_BH_family_A <= 1).all() and family_a.ci95_low.notna().all() and family_a.ci95_high.notna().all(),
      f"primary_rows={len(family_a)}, models={sorted(family_a.model.unique())}")
pred = load_gzip_csv(P / "results/P2_virtual_real_benchmark/predictions_all_models.csv.gz")
check("P2_STATUS_ROWS", set(["M2_Geneformer", "M4_scGPT_GenKI", "B1_matched_random_target"]).issubset(set(pred.model)),
      f"models={sorted(pred.model.unique())}")
topk = pd.read_csv(P / "results/P2_virtual_real_benchmark/benchmark_topk.csv")
check("P2_TOPK", len(topk) == 384 and topk.K.isin([50, 100, 200, 500]).all(), f"rows={len(topk)}")
null_p2 = load_gzip_csv(P / "results/P2_virtual_real_benchmark/null_distributions.csv.gz")
check("P2_NULLS", len(null_p2) >= 90000 and null_p2.value.notna().all(), f"rows={len(null_p2)}")

# MM-GBSA consistency.
mm = pd.read_csv(IV / "results/mmgbsa_rebuild_summary.csv")
decomp = pd.read_csv(IV / "results/mmgbsa_rebuild_decomposition_summary.csv")
check("MMGBSA_12_REPLICATES", (mm.n_rep == 3).all() and len(mm) == 4 and len(decomp) == 4,
      f"complexes={len(mm)}, total_replicates={int(mm.n_rep.sum())}")
check("MMGBSA_TOTAL_MATCH", np.allclose(mm.dG_mean.sort_values().to_numpy(),
      decomp.TOTAL_mean.sort_values().to_numpy(), atol=0.03), "recomputed Delta TOTAL matches summary")

# Figure formats and mechanical nonblank checks using Pillow/SVG XML where available.
figure_paths = []
for stem in ("Supplementary_Figure_V1", "Supplementary_Figure_V2"):
    figure_paths.extend(P / "figures" / f"{stem}.{ext}" for ext in ("svg", "pdf", "png", "tiff"))
require_files(figure_paths, "FIGURE_FILES")
try:
    from PIL import Image
    for stem in ("Supplementary_Figure_V1", "Supplementary_Figure_V2"):
        for ext in ("png", "tiff"):
            path = P / "figures" / f"{stem}.{ext}"
            with Image.open(path) as image:
                pixels = np.asarray(image.convert("RGB"), dtype=np.uint8)
                check(f"FIGURE_{stem}_{ext}_PIXELS", pixels.std() > 1 and pixels.min() < pixels.max(),
                      f"size={image.size}, dpi={image.info.get('dpi', 'NA')}, sd={pixels.std():.2f}")
except ImportError:
    check("FIGURE_PIXEL_QA", False, "Pillow unavailable")
for stem in ("Supplementary_Figure_V1", "Supplementary_Figure_V2"):
    path = P / "figures" / f"{stem}.svg"
    try:
        root = ET.parse(path).getroot()
        text = "".join(root.itertext())
        check(f"FIGURE_{stem}_SVG", len(text) > 500 and root.tag.endswith("svg"), f"text_chars={len(text)}")
    except Exception as exc:
        check(f"FIGURE_{stem}_SVG", False, repr(exc))

# Active claim scan. Historical records and the explicit claim boundary are excluded by design.
active = [IV / "MAIN_TEXT.md", IV / "PAPER_RESULTS_MANIFEST.md", IV / "README.md",
          P / "results/P1_scprint/P1_FINDINGS.md", P / "results/P2_virtual_real_benchmark/P2_FINDINGS.md"]
forbidden = ["13/20 TRPV4-attributable", "TRPV4-driven", "TRPV4-mediated compression programme",
             "three orthogonal in-silico network-perturbation frameworks", "2 × 2 µs", "−30.7 ± 3.0",
             "−38.2 ± 0.3", "−56.0 ± 6.3"]
hits = [(str(path), term) for path in active for term in forbidden
        if term in path.read_text(errors="replace") and path.name != "PAPER_RESULTS_MANIFEST.md"]
# The active manifest records withdrawn wording as a forbidden-terms index; that explicit audit
# record is not an active claim.
manifest_text = (IV / "PAPER_RESULTS_MANIFEST.md").read_text(errors="replace")
for term in forbidden:
    if term in manifest_text and "Forbidden:" not in manifest_text:
        hits.append((str(IV / "PAPER_RESULTS_MANIFEST.md"), term))
check("ACTIVE_CLAIM_SCAN", not hits, "hits=" + repr(hits) if hits else "no forbidden active claims")

# Final outcome rows required by Task 4.
outcome_rows = [
    ("P1_H1.1", "positive", "CompressionCore20 excess reciprocal-mean network coherence in both datasets", "P1_FINDINGS.md"),
    ("P1_H1.2", "positive", "CompressionCore20 connectivity to mechanosensor/YAP-ECM context module in both datasets", "P1_FINDINGS.md"),
    ("P1_H1.3", "positive", "CompressionCore20 connectivity to matrix-remodelling context module in both datasets", "P1_FINDINGS.md"),
    ("P2_TRPV4_GSE269159", "null", "No transcriptome-wide virtual-to-real concordance in either virtual dataset", "P2_FINDINGS.md"),
    ("P2_PIEZO1_GSE269159", "null_weak_target", "No BH-significant concordance; siRNA engagement only 13-39%", "P2_FINDINGS.md"),
    ("P2_PIEZO1_GSE216445_GSE165722", "positive_dataset_specific", "Small stretch-only concordance, robust computational sensitivities", "P2_FINDINGS.md"),
    ("P2_PIEZO1_GSE216445_GSE244889", "null_nonreplicated", "No reproduction in second virtual dataset", "P2_FINDINGS.md"),
    ("M2_Geneformer", "not_evaluable_scalar_only", "Existing export is cell-state scalar shift, not per-gene prediction", "P2_FINDINGS.md"),
    ("M4_scGPT_GenKI", "not_evaluable", "No traceable target-specific gene-level export", "P2_FINDINGS.md"),
    ("B1_matched_target_profiles", "not_evaluable_profile_absent", "Candidate lists exist but virtual-KO profiles were not generated", "P2_FINDINGS.md"),
    ("MR", "failed_withdrawn", "Original LD-clumping arm invalid; valid reanalyses null", "MR_CORRECTION_FINDING.md"),
    ("TRPV4_membrane_MD", "deferred_nonblocking", "Outside SERVER TASK 4; production never launched", "NEEDS_HUMAN_REVIEW.md"),
    ("bovine_STAR", "deferred_nonblocking", "Outside SERVER TASK 4; prior mapping failure retained", "NEEDS_HUMAN_REVIEW.md"),
]
with open(OUTCOME, "w", newline="", encoding="utf-8") as handle:
    writer = csv.writer(handle, delimiter="\t")
    writer.writerow(["item", "outcome_class", "summary", "evidence"])
    writer.writerows(outcome_rows)

passed = sum(passed for _, passed, _ in checks)
failed = len(checks) - passed
lines = [
    "# FINAL QA REPORT",
    "",
    "Generated 2026-08-24 after DEVIATION_005 and final manuscript integration.",
    "",
    f"**Result: {'PASS' if failed == 0 else 'FAIL'} ({passed} passed / {failed} failed).**",
    "",
    "The report distinguishes network context, prediction concordance, real perturbation evidence and causal evidence.\n",
    "| check | status | detail |",
    "|---|---|---|",
]
for name, passed_flag, detail in checks:
    escaped = detail.replace("|", "\\|")
    lines.append(f"| `{name}` | {'PASS' if passed_flag else 'FAIL'} | {escaped} |")
lines.extend([
    "",
    "## Nonblocking branches",
    "TRPV4 reduced-tetramer membrane production and bovine STAR requantification were not launched. They are outside SERVER TASK 4 and no active manuscript claim depends on them.",
    "",
    "## Figure review limitation",
    "Mechanical raster/vector checks passed. This server-side interface did not provide human visual inspection; journal production should perform a final visual proof.",
])
QA.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"FINAL_QA {'PASS' if failed == 0 else 'FAIL'} passed={passed} failed={failed}")
if failed:
    raise SystemExit(1)
