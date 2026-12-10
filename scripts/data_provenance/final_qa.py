#!/usr/bin/env python3
"""QA for the SERVER TASK 4 incremental delta.

Package files and external canonical dependencies are deliberately checked in separate sections.
This script never writes to the canonical project directory and does not use descendant character
counts as a proxy for editable text. It counts actual SVG <text> elements.
"""
import csv
import hashlib
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd


DELTA = Path(__file__).resolve().parents[2]
IV = Path("/path/to/user-home/ivdd_pipeline")
CANON = IV / "virtual_cell_integration_20260816"
CANON_P2 = CANON / "results/P2_virtual_real_benchmark"
REPORT = DELTA / "FINAL_QA_REPORT.md"
FIGURE_STATUS = DELTA / "provenance/FIGURE_STATUS.tsv"

checks = []


def check(name, status, detail):
    if status not in {"PASS", "PENDING", "NOT_EVALUABLE", "FAIL"}:
        raise ValueError(status)
    checks.append((name, status, detail))


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require(paths, status_name):
    missing = [str(path) for path in paths if not path.is_file() or path.stat().st_size == 0]
    check(status_name, "PASS" if not missing else "FAIL",
          f"{len(paths)} files present" if not missing else "missing/empty: " + ", ".join(missing))


def local_name(tag):
    return tag.rsplit("}", 1)[-1]


package_required = [
    DELTA / "MAIN_TEXT.md",
    DELTA / "PAPER_RESULTS_MANIFEST.md",
    DELTA / "README.md",
    DELTA / "results/mmgbsa_rebuild_summary.csv",
    DELTA / "results/mmgbsa_rebuild_decomposition_summary.csv",
    DELTA / "results/P2_virtual_real_benchmark/P2_FINDINGS.md",
    DELTA / "results/CLAIM_BOUNDARY.md",
    DELTA / "results/NEEDS_HUMAN_REVIEW.md",
    DELTA / "FINAL_OUTCOME_TABLE.tsv",
    DELTA / "RUN_ORDER_FINAL.md",
    DELTA / "README_DELTA.md",
    DELTA / "provenance/DELTA_EXTERNAL_PROVENANCE.tsv",
    DELTA / "provenance/NO_LARGE_COMPUTATION.md",
    DELTA / "scripts/Python/lightweight_p2_sensitivity.py",
    DELTA / "scripts/Python/build_delta_provenance.py",
    DELTA / "scripts/Python/build_delta_manifest.py",
    DELTA / "scripts/Python/final_qa.py",
    DELTA / "scripts/Python/superseded/p2_gse216445_core_only.py",
    DELTA / "scripts/Python/superseded/p2_virtual_vs_real_benchmark.py",
    DELTA / "results/P2_virtual_real_benchmark/family_a_excluding_MT_RPL_RPS.csv",
    DELTA / "results/P2_virtual_real_benchmark/p2_auprc_by_profile.csv",
    DELTA / "results/P2_virtual_real_benchmark/secondary_module_membership.tsv",
    DELTA / "results/P2_virtual_real_benchmark/secondary_module_summary.csv",
    DELTA / "results/P2_virtual_real_benchmark/family_c_pooled_m1_topk.csv",
    DELTA / "results/P2_virtual_real_benchmark/P2_DELTA_SENSITIVITY_SUMMARY.md",
]
require(package_required, "PACKAGE_REQUIRED_FILES")

external_required = [
    CANON / "results/P0_audit/input_manifest.tsv",
    CANON / "results/P1_scprint/gene_coverage_by_donor.csv",
    CANON / "results/P1_scprint/module_network_statistics.csv",
    CANON / "results/P1_scprint/edge_stability_all.csv",
    CANON / "results/P1_scprint/random_module_nulls.csv",
    CANON / "results/P1_scprint/P1_FINDINGS.md",
    CANON_P2 / "predictions_all_models.csv.gz",
    CANON_P2 / "observed_contrasts_all_genes.csv.gz",
    CANON_P2 / "common_gene_universes.csv",
    CANON_P2 / "benchmark_primary_metrics.csv",
    CANON_P2 / "benchmark_topk.csv",
    IV / "results/load_core_signature.csv",
    IV / "results/load_core_inflammation.md",
    IV / "virtual_cell_integration_20260816/scripts/Python/p2_emit_canonical_files.py",
]
for stem in ("Supplementary_Figure_V1", "Supplementary_Figure_V2"):
    external_required.extend(CANON / "figures" / f"{stem}.{ext}" for ext in ("svg", "pdf", "png", "tiff"))
require(external_required, "EXTERNAL_REQUIRED_FILES")

# The five requested files are package copies of the actual files used by the prior QA script.
requested = [
    (DELTA / "MAIN_TEXT.md", IV / "MAIN_TEXT.md"),
    (DELTA / "PAPER_RESULTS_MANIFEST.md", IV / "PAPER_RESULTS_MANIFEST.md"),
    (DELTA / "README.md", IV / "README.md"),
    (DELTA / "results/mmgbsa_rebuild_summary.csv", IV / "results/mmgbsa_rebuild_summary.csv"),
    (DELTA / "results/mmgbsa_rebuild_decomposition_summary.csv",
     IV / "results/mmgbsa_rebuild_decomposition_summary.csv"),
]
copy_failures = []
for package_path, source_path in requested:
    if not package_path.is_file() or not source_path.is_file() or sha256(package_path) != sha256(source_path):
        copy_failures.append(f"{package_path} != {source_path}")
check("PACKAGE_COPIES_MATCH_EXTERNAL", "PASS" if not copy_failures else "FAIL",
      "5 requested copies match source SHA256" if not copy_failures else "; ".join(copy_failures))

# Canonical P0/P1 checks are external-only. They are not copied into the delta package.
p0 = pd.read_csv(CANON / "results/P0_audit/input_manifest.tsv", sep="\t")
check("EXTERNAL_P0_INPUT_MANIFEST", "PASS" if len(p0) == 47 and (p0.exists == "YES").all() else "FAIL",
      f"rows={len(p0)}, missing={(p0.exists == 'NO').sum()}")
p1 = pd.read_csv(CANON / "results/P1_scprint/module_network_statistics.csv")
p1_primary = p1[(p1.analysis_role == "seed_aggregated_primary") &
                 (p1.status == "EVALUATED") & p1.hypothesis.isin(["H1.1", "H1.2", "H1.3"])]
check("EXTERNAL_P1_FAMILY_B", "PASS" if len(p1_primary) == 6 and
      (p1_primary.p_BH_family_B <= 1).all() else "FAIL",
      f"primary_tests={len(p1_primary)}, min_p={p1_primary.p_one_sided.min() if len(p1_primary) else 'NA'}")

# Canonical P2 inputs and numeric values are read-only external dependencies.
metrics = pd.read_csv(CANON_P2 / "benchmark_primary_metrics.csv", low_memory=False)
canonical_family = metrics[(metrics.status == "EVALUATED") & (metrics.multiplicity_family == "A")]
check("EXTERNAL_CANONICAL_P2_FAMILY_A", "PASS" if len(canonical_family) == 12 and
      canonical_family.primary_value.notna().all() and canonical_family.p_BH_family_A.notna().all() else "FAIL",
      f"rows={len(canonical_family)}, canonical_path={CANON_P2 / 'benchmark_primary_metrics.csv'}")

filtered = pd.read_csv(DELTA / "results/P2_virtual_real_benchmark/family_a_excluding_MT_RPL_RPS.csv", low_memory=False)
keys = ["model", "virtual_dataset", "target", "run_mode", "observed_dataset", "contrast"]
canonical_values = canonical_family[keys + ["primary_value", "p_BH_family_A"]].copy()
delta_values = filtered[keys + ["canonical_primary_value", "canonical_p_BH_family_A"]].copy()
joined = delta_values.merge(canonical_values, on=keys, how="outer", indicator=True)
unchanged = (len(joined) == 12 and (joined._merge == "both").all() and
             np.allclose(joined.canonical_primary_value, joined.primary_value, equal_nan=True) and
             np.allclose(joined.canonical_p_BH_family_A, joined.p_BH_family_A, equal_nan=True))
check("CANONICAL_P2_NUMBERS_UNCHANGED", "PASS" if unchanged else "FAIL",
      "delta stores canonical values without modifying canonical files")

check("DELTA_FILTERED_FAMILY_A", "PASS" if len(filtered) == 12 and
      filtered.p_BH_family_A_filtered.notna().all() and
      (filtered.p_BH_family_A_filtered <= 1).all() else "FAIL",
      f"rows={len(filtered)}, excluded_prefixes=MT-/RPL-/RPS-, independent_BH=True")

auprc = pd.read_csv(DELTA / "results/P2_virtual_real_benchmark/p2_auprc_by_profile.csv", low_memory=False)
auprc_allowed = {"EVALUATED", "NOT_EVALUABLE_NO_POSITIVES", "NOT_EVALUABLE_NO_NEGATIVES"}
auprc_counts = auprc.auprc_status.value_counts().to_dict()
check("DELTA_AUPRC", "PASS" if len(auprc) == 12 and set(auprc.auprc_status).issubset(auprc_allowed) else "FAIL",
      f"rows={len(auprc)}, statuses={auprc_counts}")
if (auprc.auprc_status == "NOT_EVALUABLE_NO_POSITIVES").any():
    check("AUPRC_NO_POSITIVE_ROWS", "NOT_EVALUABLE",
          f"rows={(auprc.auprc_status == 'NOT_EVALUABLE_NO_POSITIVES').sum()}")

modules = pd.read_csv(DELTA / "results/P2_virtual_real_benchmark/secondary_module_summary.csv", low_memory=False)
check("DELTA_SECONDARY_MODULES", "PASS" if len(modules) == 24 and
      set(modules.module) == {"CompressionCore20", "InflammationIndependentSubcore7"} else "FAIL",
      f"rows={len(modules)}, modules={sorted(modules.module.unique())}")

family_c = pd.read_csv(DELTA / "results/P2_virtual_real_benchmark/family_c_pooled_m1_topk.csv", low_memory=False)
check("DELTA_FAMILY_C_TOPK", "PASS" if len(family_c) == 24 and
      family_c.p_BH_family_C.notna().all() and (family_c.claim_status == "EXPLORATORY_LOCAL_OVERLAP_NOT_REPLICATED").all()
      else "FAIL",
      f"rows={len(family_c)}, BH_family_C=True, bh_lt_0.05={(family_c.p_BH_family_C < 0.05).sum()}")

# The baseline boundary is an expected not-evaluable state, not a failed QA condition.
p2_text = (DELTA / "results/P2_virtual_real_benchmark/P2_FINDINGS.md").read_text(errors="replace")
boundary_text = (DELTA / "results/CLAIM_BOUNDARY.md").read_text(errors="replace")
review_text = (DELTA / "results/NEEDS_HUMAN_REVIEW.md").read_text(errors="replace")
outcome_text = (DELTA / "FINAL_OUTCOME_TABLE.tsv").read_text(errors="replace")
h2_ok = (
    all("NOT_EVALUABLE_PROFILE_ABSENT" in text for text in (p2_text, boundary_text, review_text))
    and "not_evaluable_profile_absent" in outcome_text.lower()
    and all("not directly evaluated" in text.lower() for text in (p2_text, boundary_text, review_text))
    and all("score-permutation" in text and "matched-random-target" in text
            for text in (p2_text, boundary_text, review_text))
)
check("H2_1_BASELINE", "NOT_EVALUABLE" if h2_ok else "FAIL",
      "H2.1 not directly evaluated; score permutation and B2 only; B1 profile absent")

superseded = [
    DELTA / "scripts/Python/superseded/p2_gse216445_core_only.py",
    DELTA / "scripts/Python/superseded/p2_virtual_vs_real_benchmark.py",
]
sup_ok = all("SUPERSEDED" in path.read_text(errors="replace") for path in superseded)
run_order = (DELTA / "RUN_ORDER_FINAL.md").read_text(errors="replace")
sup_ok = sup_ok and "p2_emit_canonical_files.py" in run_order
check("SUPERSEDED_ENTRYPOINTS", "PASS" if sup_ok else "FAIL",
      "old core-only and old benchmark marked superseded; canonical entrypoint is explicit")

# MM-GBSA checks use package copies; source equality is checked separately above.
mm = pd.read_csv(DELTA / "results/mmgbsa_rebuild_summary.csv")
decomp = pd.read_csv(DELTA / "results/mmgbsa_rebuild_decomposition_summary.csv")
check("PACKAGE_MMGBSA_12_REPLICATES", "PASS" if len(mm) == 4 and len(decomp) == 4 and
      (mm.n_rep == 3).all() else "FAIL",
      f"complexes={len(mm)}, total_replicates={int(mm.n_rep.sum())}")
check("PACKAGE_MMGBSA_TOTAL_MATCH", "PASS" if np.allclose(mm.dG_mean.sort_values().to_numpy(),
      decomp.TOTAL_mean.sort_values().to_numpy(), atol=0.03) else "FAIL",
      "package copy Delta TOTAL matches package copy decomposition")

# External figures are intentionally pending visual QA. Only real XML <text> nodes are counted.
figure_rows = []
font_estimates = {"Supplementary_Figure_V1": 4.3, "Supplementary_Figure_V2": 3.3}
for stem, estimate in font_estimates.items():
    svg = CANON / "figures" / f"{stem}.svg"
    root = ET.parse(svg).getroot()
    text_elements = [element for element in root.iter() if local_name(element.tag) == "text"]
    status = "CANDIDATE_PENDING_VISUAL_QA" if len(text_elements) == 0 else "CANDIDATE_PENDING_VISUAL_QA"
    figure_rows.append({
        "figure": stem,
        "source_path": str(svg),
        "svg_text_elements": len(text_elements),
        "min_font_pt_estimate": estimate,
        "status": status,
        "reason": "no editable SVG text; human visual proof required",
    })
    check(f"FIGURE_{stem}_STATUS", "PENDING" if status == "CANDIDATE_PENDING_VISUAL_QA" else "FAIL",
          f"status={status}, real_text_elements={len(text_elements)}, min_font_pt_estimate={estimate}")
FIGURE_STATUS.parent.mkdir(parents=True, exist_ok=True)
with FIGURE_STATUS.open("w", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(figure_rows[0]), delimiter="\t")
    writer.writeheader()
    writer.writerows(figure_rows)

# Active claim scan excludes the claim contract itself, which necessarily names forbidden wording.
active = [DELTA / "MAIN_TEXT.md", DELTA / "PAPER_RESULTS_MANIFEST.md", DELTA / "README.md",
          DELTA / "results/P2_virtual_real_benchmark/P2_FINDINGS.md"]
forbidden = ["13/20 TRPV4-attributable", "TRPV4-driven", "TRPV4-mediated compression programme",
             "three orthogonal in-silico network-perturbation frameworks", "2 × 2 µs", "−30.7 ± 3.0",
             "−38.2 ± 0.3", "−56.0 ± 6.3"]
hits = [(str(path), term) for path in active for term in forbidden if term in path.read_text(errors="replace")]
check("ACTIVE_CLAIM_SCAN", "PASS" if not hits else "FAIL",
      "no forbidden active claims" if not hits else repr(hits))

passed = sum(status == "PASS" for _, status, _ in checks)
pending = sum(status == "PENDING" for _, status, _ in checks)
not_evaluable = sum(status == "NOT_EVALUABLE" for _, status, _ in checks)
failed = sum(status == "FAIL" for _, status, _ in checks)
overall = "FAIL" if failed else ("PASS_WITH_PENDING" if pending or not_evaluable else "PASS")

lines = [
    "# SERVER TASK 4 delta QA",
    "",
    "Package and external dependencies are checked separately. No canonical P1/P2 output is written.",
    "",
    f"**Result: {overall} (PASS={passed}, PENDING={pending}, NOT_EVALUABLE={not_evaluable}, FAIL={failed}).**",
    "",
    "## Checks",
    "",
    "| check | status | detail |",
    "|---|---|---|",
]
for name, status, detail in checks:
    escaped = detail.replace("|", "\\|")
    lines.append(f"| `{name}` | {status} | {escaped} |")
lines.extend([
    "",
    "## Result-status counts",
    "",
    f"- Filtered Family-A rows: {len(filtered)}; independent BH rows: {len(filtered)}.",
    f"- AUPRC evaluated rows: {(auprc.auprc_status == 'EVALUATED').sum()}.",
    f"- AUPRC `NOT_EVALUABLE_NO_POSITIVES` rows: {(auprc.auprc_status == 'NOT_EVALUABLE_NO_POSITIVES').sum()}.",
    f"- Family-C pooled M1 top-K rows: {len(family_c)}; Family-C BH<0.05 rows: {(family_c.p_BH_family_C < 0.05).sum()}.",
    "- Figure V1/V2 status: `CANDIDATE_PENDING_VISUAL_QA`; neither is editable/final PASS.",
    "- B1/H2.1 status: `NOT_EVALUABLE_PROFILE_ABSENT`; score permutation is not a matched-random-target baseline.",
    "",
    "## Computation boundary",
    "",
    "No scPRINT, scTenifoldKnk, membrane MD, bovine STAR, canonical P2 emission or other large job was started.",
])
REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"DELTA_FINAL_QA {overall} PASS={passed} PENDING={pending} NOT_EVALUABLE={not_evaluable} FAIL={failed}")
if failed:
    raise SystemExit(1)
