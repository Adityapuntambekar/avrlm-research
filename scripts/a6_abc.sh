#!/bin/bash
# A6.1b (A/B/C), one step at a time; finished steps are skipped when relaunched.
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
for s in "extract val" "score val" "extract test" "score test"; do
  set -- $s; m="runs/a6_done_$1_$2"
  [ -f "$m" ] && { echo "$(date +%H:%M:%S) skip $s (done)"; continue; }
  echo "$(date +%H:%M:%S) START $s"
  python scripts/a6_spikes.py $1 --split $2 || { echo "$(date +%H:%M:%S) ABC FAILED at $s"; exit 1; }
  touch "$m"; echo "$(date +%H:%M:%S) END $s"
done
echo "ABC DONE $(date)"