#!/bin/bash
# A7 section B: the ten taught and control runs, one after the other. Finished runs are skipped; at most 8 tries.
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
for try in 1 2 3 4 5 6 7 8; do
  echo "$(date +%H:%M:%S) SEEDS try $try"
  python scripts/a7_paper.py teach-seeds && { echo "SEEDS DONE (finished, or stopped for today) $(date)"; exit 0; }
  echo "$(date +%H:%M:%S) crashed"; sleep 30
done
echo "SEEDS GAVE UP $(date)"