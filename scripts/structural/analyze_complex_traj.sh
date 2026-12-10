#!/bin/bash
# analyze_complex_traj.sh <COMPLEX> <LIGCODE>  — backbone/ligand RMSD, Rg, SASA, H-bond occ, time-block dG
set -o pipefail; C=$1; CODE=$2
source /path/to/user-home/md_env/miniforge3/etc/profile.d/conda.sh; conda activate md
BASE=/path/to/user-home/ivdd_pipeline/results/md/$C
for R in rep1 rep2 rep3; do
  MD=$BASE/03_md/$R/md; OUT=$BASE/04_analysis_v2/mmgbsa_$R; [ -d "$MD" ] || continue
  cd "$MD"; [ -f md_whole.xtc ] || { printf "Protein\nSystem\n" | gmx trjconv -s md.tpr -f md.xtc -o md_whole.xtc -pbc mol -center >/dev/null 2>&1; }
  # backbone RMSD
  printf "Backbone\nBackbone\n" | gmx rms -s md.tpr -f md_whole.xtc -o $OUT/rmsd_backbone.xvg -tu ns >/dev/null 2>&1
  # ligand RMSD (fit on protein, rmsd on ligand)
  printf "Protein\n$CODE\n" | gmx rms -s md.tpr -f md_whole.xtc -o $OUT/rmsd_ligand.xvg -tu ns >/dev/null 2>&1
  # Rg
  echo "Protein" | gmx gyrate -s md.tpr -f md_whole.xtc -o $OUT/gyrate.xvg >/dev/null 2>&1
  # SASA
  echo "Protein" | gmx sasa -s md.tpr -f md_whole.xtc -o $OUT/sasa.xvg >/dev/null 2>&1
  # H-bond protein-ligand
  printf "Protein\n$CODE\n" | gmx hbond -s md.tpr -f md_whole.xtc -num $OUT/hbond.xvg >/dev/null 2>&1
  echo "  $C $R: rmsd/rg/sasa/hbond done"
done
