#!/bin/bash
# Stage C — sentinel LODO queue. Donors were frozen in DEVIATION_004 from pre-existing input
# features only (state-cell contribution, target pseudobulk, median-contribution control); they were
# NOT chosen from any virtual-KO result. Strict 2-concurrent limit, cores isolated from MD (0-79).
cd /path/to/user-home/ivdd_pipeline/virtual_cell_integration_20260816
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 \
       NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
R=/path/to/user-home/miniconda3/envs/ivdd_r/bin/Rscript
declare -a Q
for T in TRPV4 PIEZO1; do
  for D in Sample2 Sample7 Sample5;      do Q+=("GSE165722 $T lodo:$D"); done
  for D in Pd-62F Pc-41M Pab-24M;        do Q+=("GSE244889 $T lodo:$D"); done
done
echo "queue length: ${#Q[@]}"
i=0
for job in "${Q[@]}"; do
  while [ "$(pgrep -fc 'p2_sctenifoldknk_rerun.R')" -ge 2 ]; do sleep 20; done
  set -- $job; DS=$1; TG=$2; MD=$3
  CORE=$([ $((i % 2)) -eq 0 ] && echo 80-87 || echo 88-95)
  LOG="logs/lodo_${DS}_${TG}_${MD//:/_}.log"
  nohup nice -n 10 taskset -c $CORE $R scripts/R/p2_sctenifoldknk_rerun.R $DS $TG $MD 20260816 > "$LOG" 2>&1 &
  echo "[$(date -u +%H:%M:%S)] launched $DS/$TG $MD on $CORE"
  i=$((i+1)); sleep 10
done
while pgrep -f "p2_sctenifoldknk_rerun.R" >/dev/null; do sleep 30; done
echo "SENTINEL_LODO_QUEUE_DONE $(date -u +%H:%M:%SZ)"
