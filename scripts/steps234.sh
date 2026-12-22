#!/bin/bash
# Steps 2-4 of the 2026-12-17 plan, unattended. Log: runs/steps234.log
cd "$(dirname "$0")/.."
python scripts/a4_penalty_sweep.py
RP=$(python -c "import json;c=json.load(open('results/a4/penalty_choice.json'))['chosen'];print(c['checkpoint'] if c else '')")
if [ -n "$RP" ]; then
  python scripts/a4_eval_variant.py --name rp --spike-levels 3 --ts 1 --ckpt "$RP"
fi
python scripts/a4_int8_eval.py --name kd_s0 --model pointnet2_snn --spike-levels 3 --T 1 --ckpt runs/a4kd_w05_t2_pointnet2_snn_s0/best.pt
[ -n "$RP" ] && python scripts/a4_int8_eval.py --name rp_s0 --model pointnet2_snn --spike-levels 3 --T 1 --ckpt "$RP"
python scripts/a4_int8_eval.py --name twin_s0 --model pointnet2_ann --ckpt runs/a4quick_pointnet2_ann_s0/best.pt
SNNS="kd=runs/a4kd_w05_t2_pointnet2_snn_s0/best.pt"
[ -n "$RP" ] && SNNS="$SNNS rp=$RP"
python scripts/a4_weight_reuse.py --snn $SNNS --twin runs/a4quick_pointnet2_ann_s0/best.pt --T 1
echo "STEPS234 DONE $(date)"
