#!/bin/bash
# Plan of 2026-12-22, steps 2 (fair 2-bit ANN) and 3 (relative penalty curve), unattended.
# Log: runs/steps23b.log. Resumable copy of steps23b.sh: finished evaluations are skipped too. Each finished training run is skipped on a restart (run_a3.py).
cd "$(dirname "$0")/.."
commit () {  # $1 = message, rest = files
  msg="$1"; shift
  if python -m pytest -q > runs/pytest_last.txt 2>&1; then
    git add "$@" && git commit -q -m "$msg

Co-Authored-By: Claude <noreply@anthropic.com>" && git push -q mine v2-research
    echo "COMMITTED: $msg"
  else
    echo "PYTEST FAILED, not committed: $msg"; tail -3 runs/pytest_last.txt
  fi
}
Q2="--config configs/a4_pointnet2.yaml --models pointnet2_q2 --epochs 6 --frame-stride 3 --workers 2 --distill-weight 0.5 --distill-temp 2"
# ---- step 2: 2-bit ANN, seed 0
python scripts/run_a3.py --tag a4q2 --seeds 0 $Q2 --init-from runs/a4quick_pointnet2_ann_s0/best.pt --distill-teacher runs/a4quick_pointnet2_ann_s0/best.pt
[ -f results/a4/eval_q2_s0.json ] || python scripts/a4_eval_variant.py --name q2_s0 --model pointnet2_q2 --ts 1 --ckpt runs/a4q2_pointnet2_q2_s0/best.pt --twin-file results/a4/twin_compare.json
MORE=$(python -c "import json;q=json.load(open('results/a4/eval_q2_s0.json'))['accuracy']['1']['miou'];s=json.load(open('results/a4/eval_kd.json'))['accuracy']['1']['miou'];print(1 if q>=s-0.01 else 0)")
Q2ARGS="q2_s0=runs/a4q2_pointnet2_q2_s0/best.pt:0"
FILES="results/a4q2/a4q2_pointnet2_q2_s0.json results/a4/eval_q2_s0.json"
if [ "$MORE" = "1" ]; then
  echo "2-bit within 0.01 of the SNN (or better): running seeds 1 and 2"
  for s in 1 2; do
    python scripts/run_a3.py --tag a4q2 --seeds $s $Q2 --init-from runs/a4quick_pointnet2_ann_s$s/best.pt --distill-teacher runs/a4quick_pointnet2_ann_s$s/best.pt
    [ -f results/a4/eval_q2_s$s.json ] || python scripts/a4_eval_variant.py --name q2_s$s --model pointnet2_q2 --ts 1 --ckpt runs/a4q2_pointnet2_q2_s$s/best.pt --twin-file results/a4/twin_s$s.json
    Q2ARGS="$Q2ARGS q2_s$s=runs/a4q2_pointnet2_q2_s$s/best.pt:$s"
    FILES="$FILES results/a4q2/a4q2_pointnet2_q2_s$s.json results/a4/eval_q2_s$s.json"
  done
else
  echo "2-bit more than 0.01 below the SNN: seed 0 only"
fi
python scripts/a4_energy_parts.py --q2 $Q2ARGS
commit "A4.12: fair 2-bit ANN twin (init from twin, distillation, learned steps): accuracy and energy" $FILES results/a4/energy_parts.json scripts/a4_eval_variant.py scripts/a4_energy_parts.py scripts/a4_penalty_curve.py scripts/steps23b.sh scripts/steps23c.sh
# ---- step 3: relative penalty curve
[ -f results/a4/penalty_curve.json ] || python scripts/a4_penalty_curve.py
RP=$(python -c "import json;c=json.load(open('results/a4/penalty_curve.json'))['chosen'];print(c['checkpoint'] if c else '')")
FILES3="results/a4/penalty_curve.json results/a4rpr_w000/a4rpr_w000_pointnet2_snn_s0.json results/a4rpr_w001/a4rpr_w001_pointnet2_snn_s0.json results/a4rpr_w002/a4rpr_w002_pointnet2_snn_s0.json results/a4rpr_w005/a4rpr_w005_pointnet2_snn_s0.json"
if [ -n "$RP" ]; then
  [ -f results/a4/eval_rpr.json ] || python scripts/a4_eval_variant.py --name rpr --spike-levels 3 --ts 1 --ckpt "$RP"
  [ -f results/a4/int8_rpr.json ] || python scripts/a4_int8_eval.py --name rpr_s0 --model pointnet2_snn --spike-levels 3 --T 1 --ckpt "$RP" --out results/a4/int8_rpr.json
  python scripts/a4_energy_parts.py --q2 $Q2ARGS --snn-extra rpr="$RP":0
  FILES3="$FILES3 results/a4/eval_rpr.json results/a4/int8_rpr.json results/a4/energy_parts.json"
fi
commit "A4.13: relative firing-penalty curve (val-chosen) and evaluation of the chosen weight" $FILES3
echo "STEPS23B DONE $(date)"
