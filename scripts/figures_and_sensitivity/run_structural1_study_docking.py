#!/usr/bin/env python3
"""Re-run the six study-ligand dockings with the frozen redocking search protocol.

The script is designed for WSL Ubuntu and calls AutoDock Vina 1.2.5. It never
upgrades a study pose beyond the target-level native-redocking status.
"""
from __future__ import annotations

import csv
import hashlib
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from statistics import median


WORKSPACE = Path("/path/to/project")
INPUT = WORKSPACE / "results" / "docking"
OUT = WORKSPACE / "SERVER_TASK_4_LOCAL_REVISION_20260825" / "qa" / "structural1_local_redock"
POSES = OUT / "poses"
LOGS = OUT / "logs"
SEEDS = (42, 7, 2024)
BOX = (22.0, 22.0, 22.0)
EXHAUSTIVENESS = 32
N_MODES = 9
CPU_PER_RUN = 4

RUNS = (
    {"target": "TGFBR1", "ligand": "SB505124", "receptor": "TGFBR1/3TZM_rec.pdbqt", "ligand_file": "TGFBR1/SB505124.pdbqt", "center": (4.53, 8.72, 6.78), "redocking": "PASS", "pocket_basis": "3TZM cocrystal 085 centroid"},
    {"target": "TRPV4", "ligand": "GSK1016790A", "receptor": "TRPV4/8FC8_rec.pdbqt", "ligand_file": "TRPV4/GSK1016790A_lig.pdbqt", "center": (165.28, 111.79, 155.91), "redocking": "PASS", "pocket_basis": "8FC8 cocrystal XQ3 centroid"},
    {"target": "TRPV4", "ligand": "HC-067047", "receptor": "TRPV4/8FC8_rec.pdbqt", "ligand_file": "TRPV4/HC-067047.pdbqt", "center": (165.28, 111.79, 155.91), "redocking": "PASS_TARGET_LEVEL", "pocket_basis": "8FC8 cocrystal XQ3 centroid; not HC-specific redocking"},
    {"target": "ROCK1", "ligand": "Y-27632", "receptor": "ROCK1/2ETR_rec.pdbqt", "ligand_file": "ROCK1/Y-27632.pdbqt", "center": (51.84, 101.55, 29.63), "redocking": "FAIL", "pocket_basis": "2ETR cocrystal Y27 centroid"},
    {"target": "YAP-TEAD", "ligand": "Verteporfin", "receptor": "YAP-TEAD/3KYS_rec.pdbqt", "ligand_file": "YAP-TEAD/Verteporfin.pdbqt", "center": (-6.04, 6.43, 17.10), "redocking": "FAIL", "pocket_basis": "3KYS cocrystal P1L centroid"},
    {"target": "PIEZO1", "ligand": "Yoda1", "receptor": "PIEZO1/6B3R_rec.pdbqt", "ligand_file": "PIEZO1/Yoda1.pdbqt", "center": (300.758, 234.129, 211.995), "redocking": "NOT_APPLICABLE", "pocket_basis": "chain-A centroid of E1688/L1689/A1718/A2091/A2094/Y2095/R2098"},
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")


def first_affinity(path: Path) -> float:
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("REMARK VINA RESULT:"):
            return float(line.split()[3])
    raise RuntimeError(f"No Vina result in {path}")


def execute(spec: dict[str, object], seed: int) -> dict[str, object]:
    receptor = INPUT / str(spec["receptor"])
    ligand_file = INPUT / str(spec["ligand_file"])
    label = f"{slug(str(spec['target']))}_{slug(str(spec['ligand']))}_seed{seed}"
    pose, log = POSES / f"{label}.pdbqt", LOGS / f"{label}.log"
    cx, cy, cz = spec["center"]
    command = [
        "nice", "-n", "10", "vina",
        "--receptor", str(receptor), "--ligand", str(ligand_file),
        "--center_x", str(cx), "--center_y", str(cy), "--center_z", str(cz),
        "--size_x", str(BOX[0]), "--size_y", str(BOX[1]), "--size_z", str(BOX[2]),
        "--exhaustiveness", str(EXHAUSTIVENESS), "--num_modes", str(N_MODES),
        "--energy_range", "3", "--seed", str(seed), "--cpu", str(CPU_PER_RUN),
        "--out", str(pose),
    ]
    completed = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    log.write_text(completed.stdout, encoding="utf-8")
    result: dict[str, object] = {
        "target": spec["target"], "ligand": spec["ligand"], "seed": seed,
        "vina_version": "1.2.5", "scoring": "vina", "box_center_x_A": cx,
        "box_center_y_A": cy, "box_center_z_A": cz, "box_size_A": 22.0,
        "exhaustiveness": EXHAUSTIVENESS, "num_modes": N_MODES,
        "cpu": CPU_PER_RUN, "target_redocking_status": spec["redocking"],
        "pocket_basis": spec["pocket_basis"], "receptor_relative": spec["receptor"],
        "ligand_relative": spec["ligand_file"], "receptor_sha256": sha256(receptor),
        "ligand_sha256": sha256(ligand_file), "pose_relative": pose.relative_to(OUT).as_posix(),
        "log_relative": log.relative_to(OUT).as_posix(), "return_code": completed.returncode,
    }
    if completed.returncode == 0 and pose.exists():
        result["affinity_kcal_mol"] = first_affinity(pose)
        result["run_status"] = "PASS_RUN"
    else:
        result["affinity_kcal_mol"] = ""
        result["run_status"] = "FAILED_RUN"
    return result


def main() -> None:
    POSES.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    tasks = [(spec, seed) for spec in RUNS for seed in SEEDS]
    rows = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {pool.submit(execute, spec, seed): (spec, seed) for spec, seed in tasks}
        for future in as_completed(futures):
            row = future.result()
            rows.append(row)
            print(row["target"], row["ligand"], row["seed"], row["run_status"], row["affinity_kcal_mol"], flush=True)
    rows.sort(key=lambda row: (str(row["target"]), str(row["ligand"]), SEEDS.index(int(row["seed"]))))
    fields = list(rows[0])
    with (OUT / "study_ligand_docking_runs.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)

    summary = []
    for spec in RUNS:
        selected = [row for row in rows if row["target"] == spec["target"] and row["ligand"] == spec["ligand"]]
        scores = [float(row["affinity_kcal_mol"]) for row in selected if row["run_status"] == "PASS_RUN"]
        summary.append(
            {
                "target": spec["target"], "ligand": spec["ligand"],
                "n_successful_seeds": len(scores), "median_affinity_kcal_mol": median(scores) if scores else "",
                "min_affinity_kcal_mol": min(scores) if scores else "", "max_affinity_kcal_mol": max(scores) if scores else "",
                "representative_pose_rule": "prespecified seed42; not best-score selection",
                "representative_pose": f"poses/{slug(str(spec['target']))}_{slug(str(spec['ligand']))}_seed42.pdbqt",
                "target_redocking_status": spec["redocking"], "pocket_basis": spec["pocket_basis"],
                "interpretation": "redocking-supported target protocol" if str(spec["redocking"]).startswith("PASS") else "candidate only; no geometry validation" if spec["redocking"] == "NOT_APPLICABLE" else "unreliable orientation; score descriptive only",
            }
        )
    with (OUT / "study_ligand_docking_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader(); writer.writerows(summary)

    failures = [row for row in rows if row["run_status"] != "PASS_RUN"]
    if failures:
        raise SystemExit(f"{len(failures)} Vina runs failed")


if __name__ == "__main__":
    main()
