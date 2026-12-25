# A7 plan, 25 December (Aditya and Cowork)

Replaces the order in A7_NEXT_STEPS.md. Read: controls, teach and SemanticKITTI gate results up to de014ac.
Add sections A to D to A7_PROTOCOL.md as a dated note BEFORE running them. State what was already known: all results up to
de014ac, and the interpolated equal-memory numbers below.

## Answers to your open questions
1. 2-bit ANN in step 3: no. SNN only.
2. Point count as main baseline: yes, but at EQUAL MEMORY (section A). "Nearest" was a weak baseline; our mistake.
3. Interval for semantic minus the best simple rule: yes, in the main table.
4. Step 5: yes, it moves to the top. Taught spikes are now the paper's most important open question.
5. Gate 0.175: passed, so Part B is judged on 3 seeds. The paper gives the number and says the margin was small.
6. Note in PROGRESS: Cowork saw one SemanticKITTI test line while reading a7k_seed0.log (2-bit ANN, T=4, mIoU 0.636, dynamic
   0.133). Nothing was decided from it.

## A. Rescore at equal memory (CPU, first)
SPEC A6 (7 December) asked for a fixed budget of FINE cells, the same for all policies. foveation.py uses a share of COARSE cells
instead, so a policy that picks dense cells stores more. On test at "0.1", semantic stores about 373 fine cells per scan and point
count 691. Linear interpolation of the saved test curves (sequence 02, SNN 3-seed mean, controls as they are):

| ranking | G at 370 fine cells | G at 700 | fine cells for G = 0.88 |
|---|---|---|---|
| semantic | 0.88 | 0.93 | 377 |
| uncertainty | 0.71 | 0.83 | 984 |
| point count | 0.50 | 0.76 | 1,065 |
| height range | 0.49 | 0.75 | 900 |
| SA1 activity | 0.40 | 0.65 | 1,211 |

Please check these, then do it exactly:
- Budget = share of the scan's near fine cells (occupied 5 cm cells of the sampled points, known at run time). Take cells in rank
  order while the running total stays within the budget. Main budgets 0.1 and 0.2; also 0.05, 0.3, 0.5.
- Add one control that accounts for cost: points per occupied fine cell, highest first. A fair reviewer would ask for it.
- Val picks the best control by the mean of G at 0.1 and 0.2. Then test, once, all policies.
- Report semantic minus best control with a 95% interval (blocks of 10 neighbouring scans, 3 seeds together, as in A7.1).
- "Network guidance beats simple rules at equal memory" if the lead is at least 10 points and the interval excludes zero, at both
  budgets. Otherwise say what we got.
- The paper reports both budgets, fine cells as the main one, and says the coarse-cell version was run first and why we went back.
All steps below use this budget. Keep the old one next to it. Its rules stay reported as they were judged.

## B. Step 5: taught spikes (about 10 GPU hours, tonight)
Runs, weight 1.0 fixed: SNN seeds 1, 2 and 2-bit ANN seeds 0, 1, 2; and the weight-0 control for the same five. SNN first.
Extra baseline, important: the taught spike count is a second detector trained on moving labels. So also rank cells by the mean
MOVING-CLASS PROBABILITY (softmax) of the weight-0 control network of the same seed, and of the taught network.
Then `teach-test` once, 3-seed means at both main budgets. Fixed now:
- "Spikes can be taught to show where to look": taught spike density at least 10 points above the best control (interval of the
  difference excludes zero) and not more than 10 points below semantic.
- "Better than the network's own moving score": at least 5 points above the probability ranking of the control network, interval
  excluding zero. Otherwise: "as good as" (within 5 points) or "worse".
- If the 2-bit ANN meets the same conditions, the claim is about activity in general.
- Cost: mIoU and dynamic IoU at T=1, taught minus control, per seed.
- Same test sequence as before: say so.
Report after this. It decides the abstract.

## C. SemanticKITTI: seeds 1 and 2, plus teaching (about 9 GPU hours)
- Seeds 1 and 2 as planned. Then one taught stage for seeds 0, 1, 2, weight 1.0 as chosen on SemanticPOSS, nothing tuned.
- Parts A and B as fixed. "Teaching repeats on a second dataset" if taught spike density is at least 10 points above the control
  picked on SemanticPOSS val, at both budgets, 3-seed mean. If B fails its first condition, skip the taught stage and ask.

## D. Step 3: four more test sequences (about 15 GPU hours, SNN only)
As planned, plus one taught stage per fold (weight 1.0) if B passes its first condition. The main ordering to check becomes: semantic
above the best control, and taught spikes above the best control, at both budgets, in at least 4 of 5 sequences.

## E. Step 4: one full-length run (about 9 GPU hours). Last; dropped first if nights run short.

## Order and laptop
A (CPU), B tonight, then C, D, E. The laptop also runs another project (FedRare) in the daytime. Never two GPU jobs at once, and no
heavy CPU scoring while FedRare trains: 6 GB of GPU memory, and the paging file has already caused crashes. Check that the GPU is free
before starting. Coding, tests on synthetic data and writing can go on at any time.
