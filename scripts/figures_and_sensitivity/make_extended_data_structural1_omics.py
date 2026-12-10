#!/usr/bin/env python3
"""Build Supplementary Figure S4: target-gated docking and poses.

The layout inherits the useful information hierarchy of the author's OMICS
project (3D pose plus a compact residue map) while retaining this manuscript's
prespecified target-level validation gates and cautious interpretation.
"""
from pathlib import Path
import shutil
import subprocess

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from PIL import Image
import numpy as np
import pandas as pd


ROOT = Path(r".\SERVER_TASK_4_LOCAL_REVISION_20260825")
DOCK = Path(r".\results\docking")
QA = ROOT / "qa" / "structural1_local_redock"
FIG = ROOT / "figures"
SOURCE = FIG / "source_data"
RENDER = QA / "rendered_omics_style"
OUT = FIG / "Supplementary_Figure_S4_docking_and_poses"

SUMMARY = QA / "study_ligand_docking_summary.csv"
RUNS = QA / "study_ligand_docking_runs.csv"
CONTACTS = RENDER / "residue_proximity_source_data.csv"

TEAL = "#197C8C"
ORANGE = "#D9902F"
GREY = "#777777"
LIGHT_GREY = "#D6D6D6"
POLAR_BLUE = "#2369BD"
CLOSE_GREY = "#969696"
GREEN = "#21A43A"

STATUS_STYLE = {
    "PASS": (TEAL, "o"),
    "PASS_TARGET_LEVEL": (TEAL, "o"),
    "NOT_APPLICABLE": (ORANGE, "o"),
    "FAIL": (GREY, "o"),
}

# Low-saturation, target-identity palette adapted from the provided Prism
# forest-plot references. Colour identifies the target family; it does not
# encode affinity, potency or redocking success.
TARGET_COLORS = {
    "TGFBR1": "#4E79A7",
    "TRPV4": "#2A8C99",
    "ROCK1": "#77818C",
    "YAP-TEAD": "#A56A7C",
    "PIEZO1": "#D89A3D",
}

ROW_ORDER = [
    ("TGFBR1", "SB505124"),
    ("TRPV4", "GSK1016790A"),
    ("TRPV4", "HC-067047"),
    ("ROCK1", "Y-27632"),
    ("YAP-TEAD", "Verteporfin"),
    ("PIEZO1", "Yoda1"),
]

POSES = [
    {
        "panel": "B", "target": "TGFBR1", "ligand": "SB505124",
        "title": "TGFBR1–SB505124", "subtitle": "",
        "status_color": TEAL, "render": "TGFBR1_SB505124.png",
        "smi": DOCK / "TGFBR1" / "SB505124.smi",
    },
    {
        "panel": "C", "target": "TRPV4", "ligand": "GSK1016790A",
        "title": "TRPV4–GSK1016790A", "subtitle": "",
        "status_color": TEAL, "render": "TRPV4_GSK1016790A.png",
        "smi": DOCK / "TRPV4" / "GSK1016790A.smi",
    },
    {
        "panel": "D", "target": "TRPV4", "ligand": "HC-067047",
        "title": "TRPV4–HC-067047", "subtitle": "",
        "status_color": TEAL, "render": "TRPV4_HC067047.png",
        "smi": DOCK / "TRPV4" / "HC-067047.smi",
    },
    {
        "panel": "E", "target": "PIEZO1", "ligand": "Yoda1",
        "title": "PIEZO1–Yoda1", "subtitle": "",
        "status_color": ORANGE, "render": "PIEZO1_Yoda1.png",
        "smi": DOCK / "PIEZO1" / "Yoda1.smi",
    },
]


def configure() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "font.size": 7,
        "axes.titlesize": 7.5,
        "axes.labelsize": 7,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.6,
        "legend.fontsize": 5.9,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.7,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    })


def panel_label(ax, label: str, x=-0.06, y=1.05) -> None:
    ax.text(x, y, label, transform=ax.transAxes, fontsize=9.2,
            fontweight="bold", va="top", ha="left", color="#171717")


def win_to_wsl(path: Path) -> str:
    drive = path.drive.rstrip(":").lower()
    remainder = str(path)[2:].replace("\\", "/")
    return f"/mnt/{drive}{remainder}"


def ensure_ligand_depiction(item) -> Path:
    output = RENDER / f"{item['target']}_{item['ligand']}_2d.png"
    command = [
        "wsl", "-d", "Ubuntu-24.04", "--", "obabel",
        "-ismi", win_to_wsl(item["smi"]), "-opng", "-O", win_to_wsl(output), "--gen2d",
    ]
    completed = subprocess.run(command, check=True, capture_output=True, text=True)
    if not output.exists() or output.stat().st_size == 0:
        raise RuntimeError(f"Open Babel did not create {output}: {completed.stderr}")
    return output


def crop_white(image_path: Path, title_strip=0.0, padding=12) -> np.ndarray:
    """Crop white margins; optionally remove an Open Babel title strip."""
    image = Image.open(image_path).convert("RGB")
    array = np.asarray(image)
    if title_strip:
        array = array[: int(array.shape[0] * (1 - title_strip)), :, :]
    mask = np.any(array < 246, axis=2)
    if not mask.any():
        return array
    ys, xs = np.where(mask)
    y0, y1 = max(0, ys.min() - padding), min(array.shape[0], ys.max() + padding + 1)
    x0, x1 = max(0, xs.min() - padding), min(array.shape[1], xs.max() + padding + 1)
    return array[y0:y1, x0:x1]


def draw_score_panel(ax, summary: pd.DataFrame, runs: pd.DataFrame) -> None:
    panel_label(ax, "A", x=-0.075, y=1.04)
    # Zero-centred horizontal bars adapt the useful visual grammar of the
    # supplied Prism bidirectional-bar template (#46).  Each bar ends at the
    # median of the three prespecified docking seeds; individual seeds remain
    # visible as open circles so the bar cannot be mistaken for a biological
    # mean or a confidence interval.
    for _, row in summary.iterrows():
        y = row["row"]
        color = TARGET_COLORS[row["target"]]
        median = row["median_affinity_kcal_mol"]
        ax.barh(y, median, left=0, height=0.52, color=color, alpha=0.76,
                edgecolor="white", linewidth=0.8, zorder=1)
        subset = runs[(runs["target"] == row["target"]) & (runs["ligand"] == row["ligand"])]
        seed_offsets = {42: -0.12, 7: 0.0, 2024: 0.12}
        seed_y = [y + seed_offsets[int(seed)] for seed in subset["seed"]]
        ax.scatter(subset["affinity_kcal_mol"], seed_y, s=19,
                   facecolor="white", edgecolor=color, linewidth=1.0, zorder=3)

    labels = [
        "YAP–TEAD–verteporfin" if (t, l) == ("YAP-TEAD", "Verteporfin") else f"{t}–{l}"
        for t, l in ROW_ORDER
    ]
    ax.set_yticks(range(len(labels)), labels)
    for tick in ax.get_yticklabels():
        tick.set_color("#242424")
    ax.invert_yaxis()
    ax.axvline(0, color="#444444", lw=0.85, zorder=2)
    ax.grid(axis="x", color="#E3E6E8", linewidth=0.55)
    ax.set_axisbelow(True)
    ax.set_xlabel("AutoDock Vina score (kcal mol$^{-1}$)")
    ax.set_xlim(-7.65, 5.35)


def contact_positions(n: int):
    presets = {
        1: [(0.50, 0.90)],
        2: [(0.26, 0.85), (0.74, 0.85)],
        3: [(0.20, 0.77), (0.80, 0.77), (0.50, 0.10)],
        4: [(0.20, 0.78), (0.80, 0.78), (0.20, 0.20), (0.80, 0.20)],
        5: [(0.18, 0.78), (0.82, 0.78), (0.12, 0.30), (0.88, 0.30), (0.50, 0.08)],
        6: [(0.18, 0.80), (0.50, 0.90), (0.82, 0.80), (0.13, 0.24), (0.50, 0.08), (0.87, 0.24)],
    }
    return presets[n]


def draw_contact_map(ax, item, contacts: pd.DataFrame, ligand_png: Path) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()

    ligand_image = crop_white(ligand_png, title_strip=0.14, padding=5)
    ax.imshow(ligand_image, extent=(0.36, 0.64, 0.25, 0.73), aspect="auto", zorder=2)

    selected = contacts.sort_values("minimum_distance_A").head(6).copy()
    positions = contact_positions(len(selected))
    for (_, row), (x, y) in zip(selected.iterrows(), positions):
        polar = row["proximity_class"].startswith("short polar")
        color = POLAR_BLUE if polar else CLOSE_GREY
        anchor_x = 0.50 + 0.12 * np.sign(x - 0.50)
        anchor_y = 0.49 + 0.13 * np.sign(y - 0.49)
        ax.plot([x, anchor_x], [y, anchor_y], color=color, lw=0.9,
                ls=(0, (3, 2)), zorder=1)
        label = f"{row['residue_name']}{row['residue_number']}\n{row['minimum_distance_A']:.2f} Å"
        ax.text(x, y, label, ha="center", va="center", fontsize=5.4,
                color=color, fontweight="bold" if polar else "normal", linespacing=1.05,
                bbox={"boxstyle": "round,pad=0.20", "fc": "white", "ec": color, "lw": 0.7},
                zorder=3)

    if not selected["proximity_class"].str.startswith("short polar").any():
        ax.text(0.99, 0.98, "No short polar contact", ha="right", va="top",
                fontsize=5.0, color=CLOSE_GREY)


def draw_pose_tile(
    fig,
    spec,
    item,
    contacts: pd.DataFrame,
    ligand_png: Path,
    fixed_header_x: float | None = None,
) -> None:
    inner = GridSpecFromSubplotSpec(2, 1, subplot_spec=spec, height_ratios=[0.61, 0.39], hspace=0.02)
    pose_ax = fig.add_subplot(inner[0])
    image = crop_white(RENDER / item["render"], padding=20)
    pose_ax.imshow(image)
    pose_ax.set_axis_off()
    if fixed_header_x is None:
        pose_ax.text(-0.04, 1.085, item["panel"], transform=pose_ax.transAxes,
                     fontsize=9.2, fontweight="bold", ha="left", va="baseline",
                     color="#171717")
        pose_ax.text(0.04, 1.085, item["title"], transform=pose_ax.transAxes,
                     ha="left", va="baseline", fontsize=7.2,
                     fontweight="bold", color="#1A1A1A")
    else:
        # Image axes shrink horizontally to preserve the molecular-render aspect
        # ratio. Anchor left-column headers in figure coordinates so panels B
        # and D share the exact left edge of panel A despite different images.
        header_y = fig.transFigure.inverted().transform(
            pose_ax.transAxes.transform((0, 1.085))
        )[1]
        fig.text(fixed_header_x, header_y, item["panel"], fontsize=9.2,
                 fontweight="bold", va="baseline", ha="left", color="#171717")
        fig.text(fixed_header_x + 0.030, header_y, item["title"],
                 ha="left", va="baseline", fontsize=7.2,
                 fontweight="bold", color="#1A1A1A")
    if item["subtitle"]:
        pose_ax.text(0.04, 1.025, item["subtitle"], transform=pose_ax.transAxes,
                     ha="left", va="bottom", fontsize=5.9, color=item["status_color"])

    contact_ax = fig.add_subplot(inner[1])
    subset = contacts[(contacts["target"] == item["target"]) & (contacts["ligand"] == item["ligand"])]
    draw_contact_map(contact_ax, item, subset, ligand_png)


def main() -> None:
    configure()
    FIG.mkdir(parents=True, exist_ok=True)
    SOURCE.mkdir(parents=True, exist_ok=True)

    summary = pd.read_csv(SUMMARY)
    runs = pd.read_csv(RUNS)
    contacts = pd.read_csv(CONTACTS)
    order = pd.MultiIndex.from_tuples(ROW_ORDER, names=["target", "ligand"])
    summary = summary.set_index(["target", "ligand"]).loc[order].reset_index()
    summary["row"] = range(len(summary))

    ligand_pngs = {item["title"]: ensure_ligand_depiction(item) for item in POSES}

    # BMC full-page figure: 170 x 210 mm; title and legend remain in manuscript text.
    fig = plt.figure(figsize=(6.6929, 8.2677), facecolor="white")
    grid = GridSpec(3, 2, figure=fig, height_ratios=[0.78, 1.24, 1.24],
                    hspace=0.31, wspace=0.13)
    # Final page margins must be applied before deriving figure-coordinate
    # anchors; otherwise later adjustment would shift panel A but not B/D.
    fig.subplots_adjust(left=0.18, right=0.985, top=0.985, bottom=0.025)
    score_ax = fig.add_subplot(grid[0, :])
    draw_score_panel(score_ax, summary, runs)

    # Match the left-column panel headers to panel A's label edge. This is a
    # layout-only anchor and does not alter plot coordinates or source data.
    left_header_x = fig.transFigure.inverted().transform(
        score_ax.transAxes.transform((-0.075, 1.04))
    )[0]

    for idx, item in enumerate(POSES):
        spec = grid[1 + idx // 2, idx % 2]
        draw_pose_tile(
            fig,
            spec,
            item,
            contacts,
            ligand_pngs[item["title"]],
            fixed_header_x=left_header_x if idx % 2 == 0 else None,
        )

    fig.savefig(OUT.with_suffix(".svg"))
    fig.savefig(OUT.with_suffix(".pdf"))
    fig.savefig(OUT.with_suffix(".tiff"), dpi=600,
                pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(OUT.with_suffix(".png"), dpi=300)
    plt.close(fig)

    shutil.copy2(SUMMARY, SOURCE / "SupplementaryFigureS4_panel_a_summary.csv")
    shutil.copy2(RUNS, SOURCE / "SupplementaryFigureS4_panel_a_seed_level.csv")
    shutil.copy2(CONTACTS, SOURCE / "SupplementaryFigureS4_panels_b_e_residue_proximities.csv")
    for item in POSES:
        subset = contacts[(contacts["target"] == item["target"]) & (contacts["ligand"] == item["ligand"])]
        safe = item["title"].replace("–", "_").replace("-", "_")
        subset.to_csv(SOURCE / f"SupplementaryFigureS4_{safe}_residue_proximities.csv", index=False)


if __name__ == "__main__":
    main()
