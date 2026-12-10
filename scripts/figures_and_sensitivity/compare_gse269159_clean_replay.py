#!/usr/bin/env python3
"""Compare the isolated GSE269159 replay against returned authoritative tables."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RETURNED = ROOT.parent / "SERVER_TASK_4_P0_RETURN_20260825" / "01_extracted" / "SERVER_TASK4_P0_DELTA_20260825" / "results" / "GSE269159_corrected"
REPLAY = ROOT / "qa" / "gse269159_clean_replay" / "pipeline_root" / "results" / "GSE269159_corrected"
OUT = ROOT / "qa" / "gse269159_clean_replay" / "clean_replay_table_comparison.csv"
EXPECTED_GENERATED_OUTPUTS = (
    "GSE216445_core_genes_changed_vs_rescued.csv",
    "GSE216445_geneset_effects.csv",
    "GSE269159_IL1_overlap_corrected.csv",
    "GSE269159_PIEZO1_interaction.csv",
    "GSE269159_TRPV4_interaction.csv",
    "GSE269159_all_contrasts_genelevel.csv",
    "GSE269159_all_contrasts_genelevel.csv.gz",
    "GSE269159_module_effects.csv",
    "GSE269159_phys_supra_core_behaviour.csv",
    "GSE269159_phys_supra_program_comparison.csv",
    "GSE269159_sample_manifest_validated.csv",
    "QA1_GSK205_EMM_and_attenuation.csv",
    "QA2_interactions_by_timepoint.csv",
    "QA3_PIEZO1_knockdown_efficiency.csv",
    "QA4_phys_vs_supra_threshold_free.csv",
    "QA5_threeway_load_GSK205_timepoint.csv",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def compare(name: str) -> dict[str, object]:
    left_path, right_path = RETURNED / name, REPLAY / name
    row: dict[str, object] = {
        "file": name,
        "returned_exists": left_path.exists(),
        "replay_exists": right_path.exists(),
    }
    if not left_path.exists() or not right_path.exists():
        row["verdict"] = "MISSING"
        return row
    left, right = pd.read_csv(left_path), pd.read_csv(right_path)
    row.update(
        {
            "returned_rows": len(left),
            "replay_rows": len(right),
            "returned_columns": len(left.columns),
            "replay_columns": len(right.columns),
            "column_order_equal": list(left.columns) == list(right.columns),
            "sha256_equal": sha256(left_path) == sha256(right_path),
        }
    )
    if left.shape != right.shape or list(left.columns) != list(right.columns):
        row["verdict"] = "STRUCTURE_MISMATCH"
        return row
    numeric = [column for column in left.columns if pd.api.types.is_numeric_dtype(left[column]) and pd.api.types.is_numeric_dtype(right[column])]
    text = [column for column in left.columns if column not in numeric]
    max_diff = 0.0
    numeric_equal = True
    for column in numeric:
        a = left[column].to_numpy(dtype=float)
        b = right[column].to_numpy(dtype=float)
        equal = np.isclose(a, b, rtol=1e-12, atol=1e-12, equal_nan=True)
        if not bool(np.all(equal)):
            numeric_equal = False
        finite = np.isfinite(a) & np.isfinite(b)
        if finite.any():
            max_diff = max(max_diff, float(np.max(np.abs(a[finite] - b[finite]))))
    text_equal = all(left[column].fillna("<NA>").astype(str).equals(right[column].fillna("<NA>").astype(str)) for column in text)
    row.update(
        {
            "numeric_columns": len(numeric),
            "text_columns": len(text),
            "max_absolute_numeric_difference": max_diff,
            "numeric_equal_1e-12": numeric_equal,
            "text_equal": text_equal,
            "verdict": "PASS" if numeric_equal and text_equal else "VALUE_MISMATCH",
        }
    )
    return row


def main() -> None:
    result = pd.DataFrame(compare(name) for name in EXPECTED_GENERATED_OUTPUTS)
    result.to_csv(OUT, index=False)
    print(result[["file", "verdict", "sha256_equal", "max_absolute_numeric_difference"]].to_string(index=False))
    print(f"PASS={int((result['verdict'] == 'PASS').sum())}/{len(result)}")


if __name__ == "__main__":
    main()
