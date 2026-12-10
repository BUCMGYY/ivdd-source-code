#!/bin/bash
source /path/to/user-home/md_env/miniforge3/etc/profile.d/conda.sh
conda activate md
C=ROCK1_Y27632; CODE=Y27
BASE=/path/to/user-home/ivdd_pipeline/results/md/$C
for R in rep1 rep2 rep3; do
  MD=$BASE/03_md/$R/md; OUT=$BASE/04_analysis_v2/mmgbsa_$R
  cd "$MD" || continue
  [ -f md_whole.xtc ] || { printf "Protein\nSystem\n" | gmx trjconv -s md.tpr -f md.xtc -o md_whole.xtc -pbc mol -center >/dev/null 2>&1; }
  printf "Backbone\nBackbone\n" | gmx rms -s md.tpr -f md_whole.xtc -o $OUT/rmsd_backbone.xvg -tu ns >/dev/null 2>&1
  printf "Protein\n$CODE\n" | gmx rms -s md.tpr -f md_whole.xtc -o $OUT/rmsd_ligand.xvg -tu ns >/dev/null 2>&1
  echo "Protein" | gmx gyrate -s md.tpr -f md_whole.xtc -o $OUT/gyrate.xvg >/dev/null 2>&1
  echo "Protein" | gmx sasa -s md.tpr -f md_whole.xtc -o $OUT/sasa.xvg >/dev/null 2>&1
  printf "Protein\n$CODE\n" | gmx hbond -s md.tpr -f md_whole.xtc -num $OUT/hbond.xvg >/dev/null 2>&1
  echo "[$(date '+%T')] $R done: $(ls $OUT/{rmsd_backbone,rmsd_ligand,gyrate,sasa,hbond}.xvg 2>/dev/null | wc -l)/5"
done
