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

## Dated note, 2026-12-24 (Aditya and Cowork)
Written AFTER the validation results of A7.0 and A7.1 were known (results/a7/clearance_val.json, resolution_val.json,
commit 72e8c1d) and BEFORE any A7 test number, any taught network and any six-block number.
1. **Probe set (A7.1).** The verdict stays on the original definition. The summed error over the same cells for every
   policy (error is zero outside the probes) is reported next to it.
2. **T=1 (A7.2).** All accuracy comparisons are at T=1, also the choice in `teach` (best_val_miou in the training files is
   at T=4). Val mIoU at T=1 on all val scans for the three taught networks, the unmodified seed-0 SNN and the weight-0
   control (a4rpr_w000). The 0.01 guard compares with the unmodified SNN at T=1 and decides go/stop. T=4 is reported too.
3. **Weight-0 control (A7.2).** Reported next to the taught networks, with its own spike-density G. If the decision is go,
   it is also trained for SNN seeds 1, 2 and 2-bit seeds 0, 1, 2 (same 6 extra epochs, no attention loss), SNN first.
   Accuracy cost = taught minus control.
4. **Favoured by construction (A7.1).** The clearance share is not evidence that our policy beats the others: the measure
   reads cells the map calls moving, and semantic refines those first. What counts is the refine-all gain in cm.
5. **Interval (A7.1).** "supported" also needs the 95% interval of the refine-all gain (SNN) to exclude zero. If it
   includes zero, the paper gives the gain and interval, says the improvement is not resolved on this sequence, and keeps
   it out of the abstract and contributions. Block length and scan count do not change afterwards.
6. **True-label run (descriptive).** Clearance error, outline miss and bloat, and blocked area with TRUE labels on the
   sampled points, budgets 0 and 1: separates the effect of sampling 16,384 points from missed movers. Val, then test.
7. **Six blocks (A7.3, validation only).** Spike density from SA1-3 and FP1-3, SNN and 2-bit ANN, 3 seeds, T=1, same 3-NN
   carry-over to points. Reason: SA1 and SA2 could point at the right cells on val (0.997 / 0.845), A6.1b read only the
   last SA and last FP blocks. Rule: if the best SNN block (highest mean of G(0.1), G(0.2), 3-seed mean) is at least 10
   points above nearest at BOTH budgets, that one block is tested once, labelled a later test on the same sequence, and
   reported before the title or claims are touched. Otherwise no extra test run; the paper reports the six-block val
   table. SA3 and last FP must reproduce results/a6/spike_source_val.json.
8. **AUC (descriptive, val).** For the same blocks: AUC of a point's spike count, moving vs other labelled points within
   10 m. Well below 0.5 = the information is there but inverted, which the paper would say. No "fewest spikes" policy.

Wording for A7.0: the last SA block caps at about 0.52 at budget 0.1 on val, so "within 10 points of semantic" could not
have been met with that layer. The negative result rests on spike density being far below that cap and below nearest.

## Dated note, 2026-12-24, after the six-block val run, before any A7 test number (Claude Code)
Result of note 7 (results/a7/blocks_val.json): best SNN block SA1, G 0.536 / 0.866 at budgets 0.1 / 0.2, nearest
0.251 / 0.336. So SA1 is tested once (`blocks-test`), 2-bit ANN alongside, same block. How it is reported, fixed now: the two
conditions of the title rule separately, at both budgets on 3-seed means: (a) at least 10 points above nearest, (b) within
10 points of semantic. Only (a): "first-layer spikes carry a usable signal, weaker than the network's output".
Both: Aditya and Cowork decide about title and claims. Neither: the val finding did not hold on test. If the 2-bit ANN meets
the same conditions, the statement is about network activity, not spikes. The title does not change on this result alone.
