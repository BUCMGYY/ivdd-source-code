#!/usr/bin/env python3
"""Record source provenance for the delta package without changing source files."""
from datetime import datetime, timezone
import hashlib
from pathlib import Path


DELTA = Path(__file__).resolve().parents[2]
IV = Path("/path/to/user-home/ivdd_pipeline")
OUT = DELTA / "provenance/DELTA_EXTERNAL_PROVENANCE.tsv"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def row(role, source, package=""):
    source = Path(source)
    stat = source.stat()
    package_path = DELTA / package if package else None
    package_hash = sha256(package_path) if package_path and package_path.is_file() else ""
    return {
        "role": role,
        "source_path": str(source),
        "package_path": package,
        "bytes": stat.st_size,
        "mtime_epoch_ns": stat.st_mtime_ns,
        "mtime_utc": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
        "sha256": sha256(source),
        "package_sha256": package_hash,
        "package_copy_matches": str(bool(package_hash and package_hash == sha256(source))).upper(),
    }


requested = [
    ("requested_manuscript", IV / "MAIN_TEXT.md", "MAIN_TEXT.md"),
    ("requested_manifest", IV / "PAPER_RESULTS_MANIFEST.md", "PAPER_RESULTS_MANIFEST.md"),
    ("requested_readme", IV / "README.md", "README.md"),
    ("requested_mmgbsa_summary", IV / "results/mmgbsa_rebuild_summary.csv", "results/mmgbsa_rebuild_summary.csv"),
    ("requested_mmgbsa_decomposition", IV / "results/mmgbsa_rebuild_decomposition_summary.csv",
     "results/mmgbsa_rebuild_decomposition_summary.csv"),
]
external = [
    ("canonical_p2_predictions", IV / "virtual_cell_integration_20260816/results/P2_virtual_real_benchmark/predictions_all_models.csv.gz"),
    ("canonical_p2_observed", IV / "virtual_cell_integration_20260816/results/P2_virtual_real_benchmark/observed_contrasts_all_genes.csv.gz"),
    ("canonical_p2_universes", IV / "virtual_cell_integration_20260816/results/P2_virtual_real_benchmark/common_gene_universes.csv"),
    ("canonical_p2_metrics", IV / "virtual_cell_integration_20260816/results/P2_virtual_real_benchmark/benchmark_primary_metrics.csv"),
    ("canonical_p2_topk", IV / "virtual_cell_integration_20260816/results/P2_virtual_real_benchmark/benchmark_topk.csv"),
    ("frozen_compression_core_membership", IV / "results/load_core_signature.csv"),
    ("frozen_subcore_membership", IV / "results/load_core_inflammation.md"),
    ("canonical_p2_entrypoint", IV / "virtual_cell_integration_20260816/scripts/Python/p2_emit_canonical_files.py"),
    ("superseded_core_only_source", IV / "virtual_cell_integration_20260816/scripts/Python/p2_gse216445_core_only.py"),
    ("superseded_old_benchmark_source", IV / "virtual_cell_integration_20260816/scripts/Python/p2_virtual_vs_real_benchmark.py"),
]
for stem in ("Supplementary_Figure_V1", "Supplementary_Figure_V2"):
    for ext in ("svg", "pdf", "png", "tiff"):
        external.append((f"external_figure_{stem}_{ext}", IV / f"virtual_cell_integration_20260816/figures/{stem}.{ext}"))

rows = [row(role, source, package) for role, source, package in requested]
rows.extend(row(role, source) for role, source in external)
columns = ["role", "source_path", "package_path", "bytes", "mtime_epoch_ns", "mtime_utc", "sha256",
           "package_sha256", "package_copy_matches"]
with OUT.open("w", encoding="utf-8") as handle:
    handle.write("\t".join(columns) + "\n")
    for item in rows:
        handle.write("\t".join(str(item[column]) for column in columns) + "\n")
print(f"DELTA_PROVENANCE_DONE rows={len(rows)} output={OUT}")
