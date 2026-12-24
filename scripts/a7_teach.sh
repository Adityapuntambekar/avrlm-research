#!/bin/bash
# A7.2 teach: restarts after a crash (finished weights are skipped by run_a3.py), at most 3 tries.
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
for try in 1 2 3; do
  echo "$(date +%H:%M:%S) TEACH try $try"
  python scripts/a7_paper.py teach && { echo "TEACH DONE $(date)"; exit 0; }
  echo "$(date +%H:%M:%S) crashed"; sleep 30
done
echo "TEACH GAVE UP $(date)"