#!/bin/bash
# Mandatory launcher for every CPU-bound job of this project (DEVIATION_004 compute-hygiene rules).
# Environment variables alone proved insufficient during the 07:25Z incident, so a hard taskset
# confinement is applied as well. gmx affinity is NEVER modified; the range below is chosen from a
# READ-ONLY inspection showing gmx threads occupy cores 0-79 only.
#
# Usage: launch_cpu_job.sh <cores e.g. 80-95> <logfile> <command...>
set -u
CORES="$1"; LOG="$2"; shift 2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
       R_DATATABLE_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""

# refuse to start if the project already has 2 scTenifoldKnk jobs running (budget rule)
RUNNING=$(pgrep -fc "p2_sctenifoldknk_rerun.R" || true)
if [ "${RUNNING:-0}" -ge 2 ]; then
  echo "REFUSED: $RUNNING scTenifoldKnk jobs already running (budget: max 2 concurrent)" | tee -a "$LOG"
  exit 3
fi
nohup nice -n 19 taskset -c "$CORES" "$@" > "$LOG" 2>&1 &
PID=$!
echo "launched PID $PID on cores $CORES (nice 19, all thread env vars = 1) -> $LOG"
