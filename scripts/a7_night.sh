#!/bin/bash
# 26 December: section B (ten trainings, val check, the one test run), then SemanticKITTI seed 1 stage by stage.
# A failed training or check stops before the test. runs/PAUSE holds everything between two trainings.
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
if python scripts/a7_paper.py teach-seeds; then
  echo "TRAININGS DONE $(date)"
  if python scripts/a7_taught.py --split val && python scripts/a7_taught.py --split test; then
    echo "TAUGHT TEST DONE $(date)"
    bash scripts/a7_semkitti_seed.sh 1
  else
    echo "CHECK OR TEST STOPPED $(date)"
  fi
else
  echo "TRAININGS NOT COMPLETE, no test run $(date)"
fi
echo "NIGHT OVER $(date)"
