#!/bin/bash
# Step 1 training only (seeds 1 and 2): twin -> init from twin -> multi-level -> distillation.
# Resumable: run_a3 skips finished runs. Log: runs/overnight_seeds.log
cd "$(dirname "$0")/.."
C="--config configs/a4_pointnet2.yaml --epochs 6 --frame-stride 3 --workers 2"
for s in 1 2; do
  python scripts/run_a3.py --tag a4quick $C --models pointnet2_ann --seeds $s
  python scripts/run_a3.py --tag a4ift $C --models pointnet2_snn --seeds $s --init-from runs/a4quick_pointnet2_ann_s$s/best.pt
  python scripts/run_a3.py --tag a4ml $C --models pointnet2_snn --seeds $s --spike-levels 3 --init-from runs/a4ift_pointnet2_snn_s$s/best.pt
  python scripts/run_a3.py --tag a4kd_w05_t2 $C --models pointnet2_snn --seeds $s --spike-levels 3 --init-from runs/a4ml_pointnet2_snn_s$s/best.pt --distill-weight 0.5 --distill-temp 2 --distill-teacher runs/a4quick_pointnet2_ann_s$s/best.pt
done
echo "ALL DONE $(date)"
