#!/bin/bash
cd /path/to/user-home/ivdd_pipeline/virtual_cell_integration_20260816
export OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=2
PY=/path/to/user-home/miniconda3/envs/scprint164_gpu/bin/python
run(){ nice -n 10 taskset -c 96-103 $PY scripts/Python/p1_scprint_grn.py "$@" >> logs/p1_networks.log 2>&1 \
       && echo "  OK $*" || echo "  FAIL $*"; }
# full networks: both groups x 3 seeds
for DS in GSE165722 GSE244889; do
  for G in matrix_remodelling other_NP; do
    for S in 11 23 37; do run $DS full:$G $S; done
  done
done
# leave-one-donor-out on the state group, eligible donors (>=100 state cells), primary seed
for D in Sample2 Sample7 Sample6 Sample5 Sample8; do run GSE165722 lodo:matrix_remodelling:$D 11; done
for D in Pd-62F Pd-59F Pc-41M Pab-24M Pa-17F Pab-30M Pb-55F; do run GSE244889 lodo:matrix_remodelling:$D 11; done
echo "P1_NETWORKS_QUEUE_DONE"
