#!/bin/bash
# Secondary sensitivity seeds (11/23/37) for donor-balanced runs. Declared SECONDARY only: they never
# replace the frozen primary seed 20260816 and are aggregated within-method before any comparison.
cd /path/to/user-home/ivdd_pipeline/virtual_cell_integration_20260816
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 \
       NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
R=/path/to/user-home/miniconda3/envs/ivdd_r/bin/Rscript
i=0
for S in 11 23 37; do
  for DS in GSE244889 GSE165722; do
    for T in TRPV4 PIEZO1; do
      F="results/P2_virtual_real_benchmark/sctenifold_rerun/sctenifoldknk_${DS}_${T}_balanced-r2_seed${S}.csv"
      [ -f "$F" ] && { echo "  skip (exists) $DS/$T seed$S"; continue; }
      while [ "$(pgrep -fc 'p2_sctenifoldknk_rerun.R')" -ge 2 ]; do sleep 20; done
      CORE=$([ $((i % 2)) -eq 0 ] && echo 80-87 || echo 88-95)
      nohup nice -n 10 taskset -c $CORE $R scripts/R/p2_sctenifoldknk_rerun.R $DS $T balanced:r2 $S \
        > logs/bal_${DS}_${T}_s${S}.log 2>&1 &
      echo "[$(date -u +%H:%M:%S)] launched $DS/$T balanced seed$S on $CORE"
      i=$((i+1)); sleep 10
    done
  done
done
while pgrep -f "p2_sctenifoldknk_rerun.R" >/dev/null; do sleep 30; done
echo "SECONDARY_SEEDS_DONE $(date -u +%H:%M:%SZ)"
