#!/bin/bash
# A7 step 3a: one seed of the SemanticPOSS recipe on SemanticKITTI, five stages (scripts/overnight_seeds.sh + the 2-bit ANN).
# Usage: bash scripts/a7_semkitti_seed.sh 0. Finished stages are skipped by run_a3.py; a crashed stage is tried 3 times.
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
s=${1:?seed}
C="--config configs/a7k_pointnet2.yaml --epochs 6 --frame-stride 3 --workers 2 --seeds $s"
T="runs/a7k_ann_pointnet2_ann_s$s/best.pt"
KD="--distill-weight 0.5 --distill-temp 2 --distill-teacher $T"
stage() { while [ -e runs/PAUSE ]; do echo PAUSED; sleep 20; done; for t in 1 2 3; do timeout -k 60 120m python scripts/run_a3.py "$@" && return 0; echo "$(date +%H:%M:%S) crashed or hung (2 h limit), try $t"; sleep 30; done; echo "KITTI GAVE UP $(date)"; exit 1; }
stage --tag a7k_ann $C --models pointnet2_ann
stage --tag a7k_ift $C --models pointnet2_snn --init-from $T
stage --tag a7k_ml  $C --models pointnet2_snn --spike-levels 3 --init-from runs/a7k_ift_pointnet2_snn_s$s/best.pt
stage --tag a7k_kd  $C --models pointnet2_snn --spike-levels 3 --init-from runs/a7k_ml_pointnet2_snn_s$s/best.pt $KD
stage --tag a7k_q2  $C --models pointnet2_q2 --init-from $T $KD
echo "KITTI SEED $s DONE $(date)"
