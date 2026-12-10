#!/usr/bin/env python3
"""Render Structural 1 pose panels in the manuscript's OMICS-derived visual grammar.

The visual hierarchy is deliberately evidence-aware: a complete local protein
cartoon supplies structural context, the docked ligand and nearby residues are
shown as sticks, and blue dashes denote short polar-atom proximities only. The
script also exports the underlying residue-proximity table used by the paired
2D maps; it does not infer binding energies or interaction mechanisms.
"""
from pathlib import Path
import csv
import importlib.util
import math
import sys
import types

# Ubuntu 24.04 ships PyMOL 2.5 with one legacy ``imp.find_module`` import,
# while Python 3.12 removed that stdlib module. Supply only the path-discovery
# behavior PyMOL uses; molecular coordinates and PyMOL itself are unchanged.
if "imp" not in sys.modules:
    try:
        import imp  # noqa: F401  # Python <=3.11
    except ModuleNotFoundError:
        compat_imp = types.ModuleType("imp")

        def find_module(name, path=None):
            spec = importlib.util.find_spec(name, path)
            if spec is None:
                raise ImportError(name)
            resolved = (
                next(iter(spec.submodule_search_locations))
                if spec.submodule_search_locations
                else spec.origin
            )
            return None, resolved, None

        compat_imp.find_module = find_module
        sys.modules["imp"] = compat_imp

import pymol
from pymol import cmd


WORKSPACE = Path("/path/to/project")
DOCK = WORKSPACE / "results" / "docking"
QA = WORKSPACE / "SERVER_TASK_4_LOCAL_REVISION_20260825" / "qa" / "structural1_local_redock"
OUT = QA / "rendered_omics_style"
OUT.mkdir(parents=True, exist_ok=True)

# Use the deposited coordinate files for display because they retain chain
# identifiers. The prepared docking receptors share the same coordinate frame
# but collapse chain identifiers, which made the former ``byres`` view expand
# or fragment residues across multimeric receptors.
SYSTEMS = (
    (
        "TGFBR1_SB505124",
        "TGFBR1",
        "SB505124",
        DOCK / "TGFBR1" / "3TZM.pdb",
        QA / "poses" / "TGFBR1_SB505124_seed42.pdbqt",
    ),
    (
        "TRPV4_GSK1016790A",
        "TRPV4",
        "GSK1016790A",
        DOCK / "TRPV4" / "8FC8.pdb",
        QA / "poses" / "TRPV4_GSK1016790A_seed42.pdbqt",
    ),
    (
        "TRPV4_HC067047",
        "TRPV4",
        "HC-067047",
        DOCK / "TRPV4" / "8FC8.pdb",
        QA / "poses" / "TRPV4_HC_067047_seed42.pdbqt",
    ),
    (
        "PIEZO1_Yoda1",
        "PIEZO1",
        "Yoda1",
        DOCK / "PIEZO1" / "6B3R.pdb",
        QA / "poses" / "PIEZO1_Yoda1_seed42.pdbqt",
    ),
)


def first_vina_model(source: Path, destination: Path) -> Path:
    """Write only MODEL 1 so PyMOL cannot display all Vina modes."""
    lines = source.read_text(encoding="utf-8").splitlines()
    selected = []
    in_first = False
    saw_model = False
    for line in lines:
        if line.startswith("MODEL"):
            if saw_model:
                break
            saw_model = True
            in_first = True
            continue
        if line.startswith("ENDMDL") and in_first:
            break
        if in_first or not saw_model:
            selected.append(line)
    destination.write_text("\n".join(selected) + "\n", encoding="utf-8")
    return destination


def _distance(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def residue_contacts(target: str, ligand: str):
    """Return nearest heavy-atom proximity for residues within 4.2 A."""
    ligand_atoms = [a for a in cmd.get_model("dock_pose").atom if a.symbol != "H"]
    receptor_atoms = [a for a in cmd.get_model("pocket").atom if a.symbol != "H"]
    grouped = {}
    for atom in receptor_atoms:
        key = (atom.chain or "-", atom.resi, atom.resn)
        current = grouped.get(key)
        for latom in ligand_atoms:
            d = _distance(atom.coord, latom.coord)
            if current is None or d < current[0]:
                current = (d, atom, latom)
        grouped[key] = current

    rows = []
    polar_elements = {"N", "O", "S"}
    for (chain, resi, resn), (distance, patom, latom) in grouped.items():
        if distance > 4.2:
            continue
        is_polar = (
            distance <= 3.6
            and patom.symbol in polar_elements
            and latom.symbol in polar_elements
        )
        rows.append({
            "target": target,
            "ligand": ligand,
            "seed": 42,
            "chain": chain,
            "residue_name": resn,
            "residue_number": resi,
            "minimum_distance_A": round(distance, 3),
            "proximity_class": "short polar-atom proximity" if is_polar else "other close contact",
            "protein_atom": patom.name,
            "ligand_atom": latom.name,
            "protein_atom_index": patom.index,
            "ligand_atom_index": latom.index,
        })
    rows.sort(key=lambda x: (x["minimum_distance_A"], x["chain"], str(x["residue_number"])))
    return rows


def label_residues(rows) -> None:
    """Label a small, non-redundant set of the closest pocket residues."""
    displayed = rows[:6]
    multi_chain = len({row["chain"] for row in displayed}) > 1
    for row in displayed:
        chain = row["chain"]
        resi = row["residue_number"]
        selection = f"receptor and chain {chain} and resi {resi} and name CA"
        atoms = cmd.index(selection)
        if not atoms:
            selection = f"receptor and chain {chain} and resi {resi}"
            atoms = cmd.index(selection)
        if not atoms:
            continue
        atom_index = atoms[0][1]
        label = f"{row['residue_name']}{resi}"
        if multi_chain:
            label += f" ({chain})"
        cmd.label(f"receptor and index {atom_index}", repr(label))


def draw_polar_proximities(rows) -> None:
    """Draw at most five measured polar-atom proximities as blue dashes."""
    polar_rows = [r for r in rows if r["proximity_class"].startswith("short polar")]
    for idx, row in enumerate(polar_rows[:5]):
        cmd.distance(
            f"polar_{idx}",
            f"receptor and index {row['protein_atom_index']}",
            f"dock_pose and index {row['ligand_atom_index']}",
        )
        cmd.hide("labels", f"polar_{idx}")
        cmd.color("marine", f"polar_{idx}")


def render(name: str, target: str, ligand: str, receptor: Path, pose: Path):
    cmd.reinitialize()
    cmd.bg_color("white")
    cmd.load(str(receptor), "receptor")
    pose_one = first_vina_model(pose, OUT / f"{name}_seed42_mode1.pdbqt")
    cmd.load(str(pose_one), "dock_pose")

    # Retain protein only in the receptor object; native ligands, lipids,
    # crystallization additives and waters are excluded from this pose view.
    cmd.remove("receptor and not polymer.protein")
    cmd.remove("solvent")
    cmd.remove("(receptor or dock_pose) and hydro")
    cmd.select("pocket", "byres (receptor within 4.2 of dock_pose)")
    cmd.select("context", "byres (receptor within 10.0 of dock_pose)")
    rows = residue_contacts(target, ligand)

    cmd.hide("everything", "all")
    cmd.show("cartoon", "context")
    cmd.show("sticks", "pocket")
    cmd.show("sticks", "dock_pose")

    # OMICS-derived palette: light neutral structure, warm pocket residues,
    # vivid green ligand, and blue short-polar-distance annotations.
    cmd.color("gray85", "context")
    cmd.color("salmon", "pocket and elem C")
    cmd.color("marine", "pocket and elem N")
    cmd.color("red", "pocket and elem O")
    cmd.color("yellow", "pocket and elem S")
    cmd.color("tv_green", "dock_pose and elem C")
    cmd.color("blue", "dock_pose and elem N")
    cmd.color("red", "dock_pose and elem O")
    cmd.color("yellow", "dock_pose and elem S")
    cmd.color("forest", "dock_pose and elem F+Cl+Br+I")

    draw_polar_proximities(rows)

    cmd.set("stick_radius", 0.16)
    cmd.set("cartoon_transparency", 0.08)
    cmd.set("cartoon_smooth_loops", 1)
    cmd.set("cartoon_fancy_helices", 1)
    cmd.set("dash_width", 2.2)
    cmd.set("dash_length", 0.20)
    cmd.set("dash_gap", 0.12)
    cmd.set("orthoscopic", 1)
    cmd.set("ray_opaque_background", 1)
    cmd.set("antialias", 2)
    cmd.set("ray_trace_mode", 1)
    cmd.set("specular", 0.14)
    cmd.set("ambient", 0.48)
    cmd.set("direct", 0.62)
    cmd.set("depth_cue", 0)

    cmd.orient("pocket or dock_pose")
    cmd.zoom("pocket or dock_pose", 3.2)
    cmd.png(str(OUT / f"{name}.png"), width=1800, height=1250, dpi=300, ray=1)
    cmd.save(str(OUT / f"{name}.pse"))
    return rows


def main() -> None:
    pymol.finish_launching(["pymol", "-cq"])
    all_rows = []
    for system in SYSTEMS:
        rows = render(*system)
        all_rows.extend(rows)
        print(
            f"rendered {system[0]}: {len(rows)} residues within 4.2 A; "
            f"{sum(r['proximity_class'].startswith('short polar') for r in rows)} polar proximities",
            flush=True,
        )

    fields = [
        "target", "ligand", "seed", "chain", "residue_name", "residue_number",
        "minimum_distance_A", "proximity_class", "protein_atom", "ligand_atom",
    ]
    with (OUT / "residue_proximity_source_data.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_rows)


if __name__ == "__main__":
    main()
