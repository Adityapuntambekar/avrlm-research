# A7 protocol: experiments for the IJCNN 2027 paper

Written 2026-12-24, before any A7 number exists. Code: `scripts/a7_paper.py`, `avrlm/mapping/clearance.py`,
`SpikeAttentionLoss` in `avrlm/train.py`. A rule changes only with a dated note here saying what was already known.

**Question of the paper:** does a spiking network's activity show a robot where to look closer? By default no; predicted
labels and confidence do. Title (fixed): "Where to Look Closer: Network-Guided Variable-Resolution 2.5D LiDAR
Mapping for Energy-Constrained Ground Robots".

## A7.1 Free space around moving objects (CPU)
Why: the full height gain is only about 6 cm (37.4 -> 31.6 cm, seed 0, results/a6/foveation.json).
Primary measure: clearance error (definition in `clearance.py`; distances cut at 1 m). Also reported: unsafe share,
outline miss, outline bloat. Same scans, networks and policies as A6.1b.
Run val first, only to find bugs. Definitions stay as they are after that.
Test verdict, SNN, 3-seed mean:
- **supported** if refine-all lowers clearance error by at least 5 cm (one fine cell) AND semantic at budget 0.1
  recovers at least 70% of that AND is at least 10 points above nearest;
- otherwise the paper says so and keeps the height result, with its absolute size in cm.
Intervals: resampling blocks of 10 neighbouring scans. All on one test sequence: say so.

## A7.0 Could the tested layers point at a 50 cm cell at all? (CPU, descriptive)
The last SA block has 256 points for a 50 m radius. If its signal is too coarse, A6.1b shows a limit of that layer,
not of spikes. The script gives each block's points the TRUE moving label and scores the map.
- G of sa3 clearly above nearest (by 10 points or more): the layer could have worked; the spike result stands as it is.
- Otherwise: the last-SA result is limited by resolution, and the paper must say so. The per-point evidence is then
  the last FP block (val G 0.004 / 0.007) and results/a6/spike_by_class.json.

## A7.2 Can spikes be taught to attend? (GPU)
Extra loss: moving points should spike more than background, margin 0.3, last FP block, one value per point.
1. `teach`: SNN seed 0, weights 0.1 / 0.3 / 1.0. Choice on val only: highest mean G(0.1), G(0.2) of spike density
   among weights with val mIoU within 0.01 of the unmodified SNN and G at least 10 points above nearest at both
   budgets. None qualifies = STOP, reported as a one-seed negative.
2. `teach-seeds`: SNN seeds 1, 2 and the 2-bit ANN seeds 0, 1, 2 at that weight.
3. `teach-test`: once. "Spikes can be taught to attend" only if spike density is within 10 points of semantic AND 10
   above nearest at both budgets. If the 2-bit ANN passes too, the claim is about activity in general, not spikes.
   mIoU and dynamic IoU changes are reported next to it.
`run_a3.py` writes test accuracy into each training file. Do not open it before step 3.
Limits to state: this uses the same test sequence as A6.1b, a second look; the signal exists only at the network's
last block, so it saves no network energy and is NOT an "early exit" result.

## Not in this paper
Gated updates (A6.2), Lens, a second dataset, chip measurements.
