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

## Dated note, 2026-12-24, evening (Aditya and Cowork): steps 1, 3a, 3, 4
Written AFTER all A7 test results of b3ec274 were known (clearance, resolution, truelabel, blocks) and while `teach` was
training; BEFORE any number of the steps below.
Reading of b3ec274: free space fails its rule (3.1 cm, 95% interval 1.8 to 4.4, bar 5 cm) and the unsafe share rises with
refinement, with true labels too; reported openly, kept out of abstract and contributions. SA1 meets condition (a) only, the
2-bit ANN likewise: about activity, not spikes. The finding is about WHERE in the network: the first block points at moving
objects, the deeper blocks read here do not. Title unchanged.

**Step 1, simple controls (CPU).** Near cells ranked without a network by (i) maximum height, (ii) height range, (iii) point
count, (iv) mean intensity; highest first; same points, cells, budgets and scoring as A7.3. Val picks the best control by the
mean of G(0.1), G(0.2). Test: all four, once; the rule uses the control picked on val.
- SA1 at least 10 points above it at both budgets: "activity carries more than simple geometry".
- Control at least 10 points above SA1 at both budgets: say that instead.
- Anything else: "first-block activity does no better than a hand-written rule", stated wherever SA1 is mentioned.
Reported before any claim is touched.

**Step 3a, SemanticKITTI.** Every 10th scan of sequences 00-10 (2,330 scans), fetched by range requests. Test 08; train 00-07,
09, 10, last 10% of each = val; class weights from this training split. Same 3 classes; labels 252-259 = moving (2), their
non-moving versions = 1; no motion rule. Same recipe as SemanticPOSS (twin, init, multi-level, distillation, 2-bit ANN,
every 3rd training scan, 6 epochs, T=1), seeds 0, 1, 2; seed 0 first, then report the gate and stop.
Pre-check before training: scans and points within 10 m on 08, moving vs still, for vehicles, people, riders. Fewer than 50 test
scans with a moving object within 10 m: stop and ask.
- Gate: SNN seed 0, val dynamic IoU at T=1, threshold 0.15.
- Part A, judged whatever the gate says: SA1 above nearest and SA3 below nearest, both budgets, 3-seed means. True: "the
  activity pattern repeats on a second dataset".
- Part B, only if the gate is passed: semantic above SA1 at both budgets. True: "label guidance repeats too".
- Gate failed: no claim about the policy ranking on this dataset; give the numbers with the dynamic IoU and say that one scan
  cannot separate a moving car from a parked one.
- Descriptive, both datasets: the same G with ALL movable objects, moving or not, as the target.
- No change of classes, input or training to raise the dynamic IoU after seeing it. Reported whatever comes out.

**Step 3, leave one sequence out.** Test on 00, 01, 04, 05 in turn; train on the other four of {00, 01, 02, 04, 05}, val = last
10% of each; class weights per fold; seed 0; nothing else changes. Every 5th scan, T=1. Policies: semantic, uncertainty,
nearest, random, SA1, SA3, the control of step 1; also mIoU, dynamic IoU, clearance gain, unsafe share. The ordering semantic >
SA1 > nearest > SA3 "holds across sequences" if true at both budgets in at least 4 of 5 (02 = existing seed 0). To state:
settings were chosen earlier using val parts of these sequences. A test checks that no fold's test scans reach training, val or
class weights.

**Step 4, one full-length check.** Twin 12 epochs on all training scans; SNN from it in one stage (3 levels, distillation 0.5,
temperature 2, 12 epochs, all scans); seed 0, test on 02, T=1. mIoU, dynamic IoU, G for semantic, nearest and six blocks,
clearance gain. Descriptive.
**Step 5** (only if `teach` says go): controls and seeds, then `teach-test` once.
Order: 1, 2 (`teach`), 3a seed 0, 3, 3a seeds 1 and 2, 4, 5. If nights run short before 12 January: drop 5, then 4.

## Dated note, 2026-12-25 (Aditya and Cowork): equal memory, step 5 first. Source: A7_PLAN_25DEC.md
Written AFTER all results up to de014ac were known (controls on test, `teach` on val, SemanticKITTI gate 0.175) and after the
interpolated equal-memory numbers below had been computed from the saved TEST curves; BEFORE any exact equal-memory number and
before any run of section B, C or D. Replaces the order of 24 December. Step 3 stays without the 2-bit ANN.

**A. Equal memory (CPU).** SPEC A6 (7 December) asked for a fixed budget of FINE cells, the same for every policy. The code used a
share of COARSE cells, so policies that pick dense cells stored more: at "0.1" on test semantic 373 and point count 691 fine cells
per scan. Recomputed by Claude Code from results/a7/blocks_test.json and controls_test.json (linear interpolation, sequence 02):
| ranking | G at 370 | G at 700 | fine cells for G = 0.88 |
|---|---|---|---|
| semantic | 0.880 | 0.929 | 369 |
| uncertainty | 0.707 | 0.830 | 992 |
| point count | 0.504 | 0.757 | 1,065 |
| height range | 0.485 | 0.745 | 900 |
| SA1 activity | 0.397 | 0.652 | 1,211 |
Refining everything stores 2,110 fine cells per scan, so the new budgets 0.1 and 0.2 are about 211 and 422: stricter than the
old ones (new 0.2 is close to old 0.1 for semantic).
- Budget = share of the scan's near fine cells (occupied 5 cm cells of the sampled points). Main 0.1 and 0.2; also 0.05, 0.3, 0.5.
- New control: points per occupied fine cell, highest first.
- Val picks the best control by the mean of G(0.1), G(0.2); then test, once, all policies.
- Semantic minus best control with a 95% interval (blocks of 10 neighbouring scans, 3 seeds together). "Network guidance beats
  simple rules at equal memory" if the lead is at least 10 points and the interval excludes zero, at both budgets.
- The paper reports both budgets, fine cells as the main one, and says the coarse-cell version came first and why we went back.
All later steps use this budget; the old one is kept next to it and its rules stay reported as judged.

**B. Taught spikes.** Weight 1.0 fixed. Runs: SNN seeds 1, 2 and 2-bit ANN seeds 0, 1, 2, each with a weight-0 control (same 6
extra epochs); SNN seed 0 exists (a7t_w10, control a4rpr_w000). SNN first; taught and control of one seed run one after the other.
Extra baseline: cells ranked by the mean moving-class probability (softmax) of the control network, and of the taught network.
`teach-test` once, 3-seed means, both main budgets:
- "Spikes can be taught to show where to look": taught spike density at least 10 points above the best control (interval of the
  difference excludes zero) and not more than 10 points below semantic.
- "Better than the network's own moving score": at least 5 points above the control network's probability ranking, interval excluding
  zero. Otherwise "as good as" (within 5 points) or "worse".
- 2-bit ANN meets the same conditions: the claim is about activity in general.
- Cost: mIoU and dynamic IoU at T=1, taught minus control, per seed. Same test sequence as before: say so.

**C. SemanticKITTI.** Seeds 1, 2, then one taught stage for seeds 0, 1, 2 (weight 1.0, nothing tuned). Parts A and B as fixed on
24 December. "Teaching repeats on a second dataset": taught spike density at least 10 points above the control picked on SemanticPOSS
val, both budgets, 3-seed mean. If B fails its first condition: skip the taught stage and ask.
**D. Step 3.** As planned, plus one taught stage per fold if B passes its first condition. Main ordering: semantic above the best
control, and taught spikes above the best control, both budgets, at least 4 of 5 sequences.
**E. Step 4** last, dropped first. Order: A, B, C, D, E.

Open when this note was committed (they concern scoring only, not the training runs of B); to be settled before any scoring:
(1) what happens when the next cell does not fit the budget; (2) which network's semantic ranking B compares with; (3) the wording
when a lead is above 5 points but its interval includes zero, or when the two budgets disagree.

### Addition to the note of 25 December, same day (Aditya and Cowork): the open points, settled before any run of A to E
1. **Budget filling (A).** A cell that does not fit is skipped and the next ones are tried; the same procedure for every policy, the
   oracle included. The share of the budget each policy actually used is reported. Reason, measured on val without computing any G:
   stopping at the first cell that does not fit uses 98.1% (semantic) and 95.6% (point count) of budget 0.1, skipping 99.8% for both.
2. **"Not more than 10 points below semantic" (B)** must hold against the control network's semantic ranking AND the taught network's own.
3. **5-point comparisons (B), per budget, with the 95% interval of the difference:** better = lead of at least 5 points and the interval
   excludes zero; worse = at least 5 points behind and the interval excludes zero; as good as = the whole interval lies between -5
   and +5; anything else = not resolved. If the two budgets disagree: report each, no overall claim. (Replaces "as good as (within 5
   points) or worse" above.)
4. **The taught network's own moving probability (B)** gets a verdict by the same rule. The control already has the same extra training,
   so this separates "the loss improved the whole network" from "the spikes are a better read-out". "Better than the network's own
   moving score" needs "better" against BOTH probabilities. Better than the control's only: "the teaching loss helps the network; the
   spikes are not a better read-out".
5. **Order and evenings.** A first, once the full test suite passes and the other project is off the PC; then B, SNN runs first.
   `teach-test` stays ONE run after all ten trainings, no early look after the four SNN runs. No training starts that cannot finish
   before the PC goes off.

### Section A result and one addition, 26 December, before any run of B (Claude Code)
results/a7/memory_test.json: best control on val = maximum height; semantic minus maximum height on test +60.9 (39.8 to 85.1) and +40.4
(15.2 to 73.9) points at budgets 0.1 and 0.2 for the SNN: the rule is met. On test maximum height is NOT the strongest control, point count
is (0.310 / 0.552 against 0.140 / 0.471). The rule stays as fixed; section B therefore also reports taught spikes minus EVERY control
with intervals, descriptive only, no verdict changes.
