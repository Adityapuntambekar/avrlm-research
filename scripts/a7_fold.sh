#!/bin/bash
# A7 step 3: leave one sequence out, seed 0, the SemanticPOSS recipe (four stages, SNN only).
# Usage: bash scripts/a7_fold.sh 00 (after python scripts/a7_folds.py 00). Finished stages are skipped by run_a3.py; a crashed stage is tried 3 times.
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
q=${1:?test sequence}; s=0
C="--config configs/a7f_$q.yaml --epochs 6 --frame-stride 3 --workers 2 --seeds $s"
T="runs/a7f${q}_ann_pointnet2_ann_s$s/best.pt"
KD="--distill-weight 0.5 --distill-temp 2 --distill-teacher $T"
stage() { for t in 1 2 3; do timeout -k 60 120m python scripts/run_a3.py "$@" && return 0; echo "$(date +%H:%M:%S) crashed or hung (2 h limit), try $t"; sleep 30; done; echo "FOLD GAVE UP $(date)"; exit 1; }
stage --tag a7f${q}_ann $C --models pointnet2_ann
stage --tag a7f${q}_ift $C --models pointnet2_snn --init-from $T
stage --tag a7f${q}_ml  $C --models pointnet2_snn --spike-levels 3 --init-from runs/a7f${q}_ift_pointnet2_snn_s$s/best.pt
stage --tag a7f${q}_kd  $C --models pointnet2_snn --spike-levels 3 --init-from runs/a7f${q}_ml_pointnet2_snn_s$s/best.pt $KD
echo "FOLD $q DONE $(date)"
