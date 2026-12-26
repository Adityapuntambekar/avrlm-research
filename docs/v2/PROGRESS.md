# AVRLM v2 — PROGRESS (living log; newest entry at the bottom)

Claude Code: read the last two entries at session start; append a HANDOFF block at session end (format in COLLAB_PROTOCOL.md).

## Status board
| Phase | Status | Key result file |
|---|---|---|
| A0 Honesty fixes | DONE (2026-12-07) | results/a0/gating_v1.json |
| A1 Energy profiler v2 | DONE (2026-12-07) | results/a1/energy_v1.json |
| A2 Real data loaders (SemanticPOSS) | TODO | results/a2/class_stats.json |
| A3 Harness + ANN twin | TODO | results/a3/ |
| A4 Spiking PointNet++ | TODO | results/a4/ |
| A5 Temporal events | TODO | results/a5/ |
| A6 Foveation + gating | TODO | results/a6/ |
| A7 Tables & figures | TODO | results/tables/ |
| A8 Deployment (opt.) | TODO | results/a8/ |
| A9 App polish | TODO | — |

## Open questions for the paper chat
- (none)

## In progress
- (none)

## Log
### HANDOFF — setup — 2026-12-05
Status: DONE
What changed: build pack added (docs/v2/SPEC.md, docs/v2/PROGRESS.md, CLAUDE.md appendix)
Acceptance: n/a
Key numbers: none yet
Surprises: none
Open questions: none
Next: A0.1 — load trained weights in integration_pipeline.py

### HANDOFF — A0 — 2026-12-07
Status: DONE
What changed:
- avrlm/models/pointwise.py: PointwiseSNN (honest name, identical parameters); spiking_model.py is now a shim (SpikingPointNet = PointwiseSNN).
- integration_pipeline.py: loads snn_weights.pth via load_trained_model(), raises FileNotFoundError if missing; stray sys.path hack removed.
- scripts/measure_gating.py -> results/a0/gating_v1.json (50 frames of the dashboard driving sequence).
- README: "Spiking PointNet++" wording replaced by PointwiseSNN.
- tests/v2/test_integration_loads_weights.py (3 tests).
Acceptance: python -m pytest -q -> 49 passed (41 v1 + 8 v2). results/a0/gating_v1.json exists.
Key numbers (results/a0/gating_v1.json; weights = the user's trained snn_weights.pth, md5 ac4f6b04):
- points with output spikes: 100.0%
- touched cells recomputed per frame (frames 1-49): 100.0%  -> v1 spike gating skips nothing
- firing rates: lif1 0.220, lif2 0.263, lif3 0.375
Surprises: none beyond the expected (gating is a no-op because the 3-unit output layer fires for every point).
Next: A1.

### HANDOFF — A1 — 2026-12-07
Status: DONE
What changed:
- avrlm/energy.py: EnergyMeter (forward hooks): per-layer MACs (analog input, optional static-input caching), ACs (spike input x fan-out), membrane updates, firing rates, break-even rate, memory term (5 pJ per 32-bit SRAM access), ANN-twin MACs.
- profiler.py: EdgeProfiler now wraps EnergyMeter; needs profiler.attach(model). v1 keys kept; energy_saved_pj = ANN - SNN energy incl. memory (can be negative). Unattached profiler returns NaN, never fake savings.
- attach() added in dashboard_driving.py, dashboard_pro.py, engine_adapter.py, synthetic_train_loop_v5.py; dashboard labels now read "Energy vs ANN twin" (negative = SNN costs more); engine_adapter spike_rate = mean hidden firing rate.
- tests/v2/test_energy.py (hand-computed toy net, 3 tests), tests/v2/test_profiler_compat.py (2 tests).
- scripts/profile_energy.py -> results/a1/energy_v1.json.
Acceptance: toy-net counts match hand arithmetic exactly; 49 passed.
Key numbers (results/a1/energy_v1.json; per frame of 8,192 points; same trained weights):
- SNN 310.3 uJ ops / 1354.4 uJ +memory vs ANN twin 332.8 / 694.6 uJ -> SNN/ANN = 0.93 (ops), 1.95 (+mem)
- with layer-1 caching: SNN/ANN = 0.67 (ops), 1.69 (+mem)
- conv2 input firing rate 0.220 vs break-even 0.163; conv3 0.263 vs 0.163 -> both above break-even
Surprises / deviations: the v1 SNN is NOT more efficient than its ANN twin once memory is counted. This is the honest baseline the paper's Table I row "Pointwise SNN (v1)" will show; it motivates A5 (sparse event input) and lower T.
Re-run on your trained weights:  python scripts/measure_gating.py --weights snn_weights.pth  &&  python scripts/profile_energy.py --weights snn_weights.pth
Next: A2 (needs SemanticKITTI download).

### SPEC PATCH — 2026-12-08 (from the paper chat)
- A2 switched from SemanticKITTI (80 GB) to SemanticPOSS (2,988 scans, KITTI format, many moving objects); moving labels derived from instance motion with poses; KISS-ICP odometry as fallback if poses are missing. Optional nuScenes-lidarseg mini.
- A5 gains task 5: pose-noise robustness sweep (motivated by SLAM front ends such as AIT's SLAMLab).
- A7 tables now on SemanticPOSS; SemanticKITTI only cited.
Next: A2 — user downloads SemanticPOSS first.

### HANDOFF — A2 — 2026-12-09 (stopped mid-phase at the user's request)
Status: IN PROGRESS — code + tests done; full data check not yet run.
What changed:
- avrlm/data/kitti_format.py: KittiFormatDataset (NumPy only): velodyne/labels readers (low 16 bits semantic, high 16 instance), poses (Tr^-1 P Tr), 3-class remap, moving labels from world-frame instance centroids (> 0.3 m over +-2 frames), splits with a contiguous 10% val block at the end of each train sequence, crop 50 m / voxel 0.1 m / sample N with back-projection indices.
- avrlm/data/semposs.py (SemanticPOSS wrapper); configs/remap_semposs.yaml (remap, moving rule, splits, sampling).
  Deviation from SPEC: code lives in avrlm/data/, not data/ (data/ is git-ignored for the dataset).
- tests/v2/test_kitti_format_loader.py: synthetic 2-frame fixture (ego moves 1 m and turns 90 deg; parked car stays static, driving car becomes dynamic), remap, ignore, calib, splits, sampling. pytest -q -> 54 passed.
- scripts/check_data.py: one sequence per call (--seq NN, cached in results/a2/parts/), then a merge step writes class_stats.json, moving_label_stats.json, moving_frames.png.
Facts found in the real data (checked on the laptop):
- Sequences 01-05 are numbered from 000001, 00 from 000000; line k of poses.txt = k-th sorted scan (loader handles this).
- calib.txt Tr is identity; instance ids are consistent across a sequence (POSS docs + checked on 3 frames); bikes (21) have no instance ids, so they can never be "moving" (always static).
- ~66k points per scan; reading + labelling takes ~35 s per sequence on the laptop VM.
Partial run (laptop VM, console output only, NOT yet in a results file; re-run to get the files):
- seq 00 moving instances: car 75, person 15, 2+ person 4, rider 5
- seq 01 moving instances: car 54, person 176, 2+ person 7, rider 25
Open questions / next session:
1. Car count looks high: likely parked cars whose visible centroid shifts as the UGV drives past. Check against moving_frames.png and the per-track displacement; if needed, tighten the rule (e.g. bounding-box centre or a higher threshold for cars) and record it in the config.
2. Test split: SemanticPOSS paper says "part 3" is the test set; we use sequence 03. If parts count from 1 it is 02. Confirm before A3.
Run next session (on the laptop, repo root):
  for s in 00 01 02 03 04 05; do python scripts/check_data.py --root data/semanticposs/dataset --seq $s; done
  python scripts/check_data.py --root data/semanticposs/dataset
Next: finish A2 (run above, check moving labels, write stats into this file with their results files), then A3.

### NOTE — A2 / A5 input — 2026-12-12: SLAMLab trajectories from AIT
Clemens Hofbauer (AIT) ran SLAMLab on SemanticPOSS sequences 00 and 02 (folder 20261211_semanticPoss_SLAMLab, kept outside the repo in the user's Downloads; ~2.4 GB, not committed). Contents per sequence: trajectory (KITTI/TUM/CSV), per-scan .ply clouds, final map as 50 m .laz tiles, config and logs.
scripts/compare_slamlab.py compares SLAMLab with SemanticPOSS poses (rigid SE(3) alignment, no scale). Numbers from results/a2/slamlab_vs_dataset.json:
- seq 00 (219.6 m): ATE rmse 0.259 m (max 0.490); RPE 1 frame median 2.02 cm / 0.087 deg; RPE 1 s median 3.99 cm; end gap 1.00% of distance
- seq 02 (196.6 m): ATE rmse 0.193 m (max 0.405); RPE 1 frame median 2.14 cm / 0.074 deg; RPE 1 s median 4.32 cm; end gap 1.36%
Interpretation: two independent estimates agree to ~0.2-0.3 m over ~200 m and ~2 cm per frame. Neither is ground truth (dataset has no per-point timestamps, so no deskewing). Use: (1) supports the pose-based moving labels; (2) gives a realistic pose-error level for the A5 pose-noise sweep; also run A5 with SLAMLab poses as a "real alternative pose source" condition. Seq 02 shows a short spike to ~40 cm at ~36 s (see results/a2/slamlab_vs_dataset.png); not yet investigated.
Credit: cite SLAMLab / acknowledge C. Hofbauer and AIT (permission requested 2026-12-12).

### HANDOFF — A2 — 2026-12-12
Status: DONE
Decisions (user approved 2026-12-12; deviations from SPEC A2):
- Split: train 00, 01, 04, 05; test 02; 03 reported as "test_static" (ground/static only). Reason: sequence 03 has no instance ids, so moving vs parked cannot be labelled there. SemanticPOSS paper names "part 3" as test; the paper must state this deviation.
- Moving rule: windowed rule (> 0.3 m over +-2 frames) AND whole-track net displacement > 5 m (car) / 2 m (people, rider, bike). Reason: parked cars' partial-view centroids drift 1-3 m; old rule flagged ~all parked cars (seq 00: 75 of 76 car tracks).
- Corrupt points: 1,919 points in seqs 03-05 (1,903 in 05) have |coord| > 10 km; loader keeps them in place but labels them ignore and never samples them (MAX_VALID_RANGE_M = 1000).
Tests: pytest -q -> 56 passed (new: parked-car drift case, which fails without the track rule; split test; corrupt-point test).
Key numbers (results/a2/class_stats.json, results/a2/moving_label_stats.json):
- frames: train 1789, val 199, test 500 (seq 02), test_static 500 (seq 03)
- dynamic share of labelled points: train 1.17%, val 1.46%, test 1.43%
- median points per scan after 50 m crop + 0.1 m voxel: train 47,456, test 51,580 (1 training frame has fewer than N = 16,384 points and is padded by repeats)
- moving instances (all seqs): person 246, 2+ person 51, rider 60, car 8
Eyeball check: results/a2/moving_frames.png (seq 02 scans 000051/000251/000451): dynamic points are person-sized blobs on paths; parked cars static.
Next: A3 (training harness + ANN twin) on the user's RTX 4070 via Claude Code.

### In progress — A3 — 2026-12-12
Plan: harness written and tested in the cloud (CPU); training runs on the user's RTX 4070 laptop (the laptop VM Claude can reach has no GPU).
- avrlm/models/twins.py: make_ann_twin (LIF -> ReLU, output LIF -> identity logits, T -> 1).
- avrlm/train.py: train (AdamW, cosine LR, grad clip 1.0, sqrt-inverse-frequency class-weighted CE from results/a2/class_stats.json, bf16 autocast for ANN only, best checkpoint by val mIoU) + eval on test seq 02 (mIoU, per-class IoU, confusion, latency at batch 1, A1 energy report). SNN logits = output spike counts summed over T.
- configs/a3_pointwise.yaml (8 epochs, batch 8, N 16384, lr 2e-3); scripts/train.py (one run); scripts/run_a3.py (2 models x 3 seeds -> results/a3/<run>.json + results/a3/summary.json; log in runs/a3_log.txt; resumable; --smoke).
- tests/v2/test_a3_harness.py (twin, IoU with ignore, class weights, tiny end-to-end CPU run for both models). pytest -q -> 61 passed.
User runs on the laptop:  python scripts/run_a3.py --smoke   then   python scripts/run_a3.py

### HANDOFF — A3 — 2026-12-12
Status: DONE
Hardware note: the training GPU reports itself as "NVIDIA GeForce RTX 4050 Laptop GPU" (results/a3/*.json "gpu"), not the RTX 4070 assumed in CLAUDE.md. Check its VRAM before A4 (a 4050 Laptop usually has 6 GB, vs 8 GB planned) and size N / batch accordingly.
Runs: PointwiseSNN (T=10) vs PointwiseANN twin, seeds 0/1/2, 8 epochs, batch 8, N=16384, test = seq 02 (500 scans), sampled points. Windows needed --workers 2 and a 16-32 GB paging file (WinError 1455 with 4 workers). Log: results/a3/train_log.txt.
Key numbers (results/a3/summary.json and results/a3/a3_*.json; mean +- std over 3 seeds):
- PointwiseSNN: test mIoU 0.559 +- 0.005; IoU drivable 0.672, static 0.892, dynamic 0.113
- PointwiseANN: test mIoU 0.571 +- 0.006; IoU drivable 0.700, static 0.905, dynamic 0.109
- energy per frame (A1 meter, one test frame per run): SNN 574 +- 24 uJ ops / 2,406 +- 154 uJ with memory; ANN 666 / 1,389 uJ -> SNN/ANN = 0.86 (ops), 1.73 (with memory)
- SNN mean firing rate 0.20-0.23; conv2 input rate 0.166 vs break-even 0.163 (seed 0), conv3 0.141 (below)
- latency per frame on GPU (batch 1): SNN 11-23 ms (varies with laptop load), ANN 0.7-0.8 ms. GPU latency is not the SNN's target metric; report with that caveat.
Note: summary.json's energy fields use seed 0 only; the mean +- std above is computed over all three run files.
Surprises: none for accuracy (dynamic IoU ~0.11 for both, as SPEC predicted: pointwise models cannot see motion). Energy: as in A1, the SNN costs more than its twin once memory is counted.
Known inefficiency: val dataset recomputes motion labels already computed for train (same sequences): ~2-3 min per run. Fix before A4.
Next: A4 (Spiking PointNet++ backbone).

### In progress — A4 — 2026-12-13
GPU confirmed by user (nvidia-smi): RTX 4050 Laptop, 6,141 MiB. Plan sized for 6 GB.
Done in the cloud (CPU), pytest -q -> 69 passed:
- avrlm/models/pointnet2_snn.py: PointNet2SNN, pure torch (chunked cdist, no torch_cluster). SA x3 (FPS -> ball query r = 0.5/1/2 m, K=32 -> Conv2d+BN+LIF MLP -> max over K), FP x3 (3-NN inverse-distance + skip + Conv1d+BN+LIF), head + non-spiking leaky-integrator readout (membrane averaged over T). Geometry computed once per forward (time-independent). train_T=1 / infer_T=4 (Spiking PointNet trick). 344k params. LIF reset done per module (snntorch.utils.reset misses LIFs nested in Sequential).
- twins.py: resets LIF membranes before deepcopy; ANN twin of PointNet2SNN sets train_T = infer_T = 1.
- train.py: builds pointnet2_snn / pointnet2_ann; val shares train's motion labels (fixes A3 double computation).
- configs/a4_pointnet2.yaml (20 epochs, batch 2, N 16384); scripts/a4_memcheck.py (peak memory + step time for N 16384/8192 x batch 4/2); scripts/run_a3.py generalised (--tag, --models, --batch-size, --num-points).
- tests/v2/test_pointnet2_snn.py: FPS, ball query, 3-NN, shapes + timestep trick + twin, overfit 10 synthetic frames > 90% for SNN and ANN (CPU). Harness end-to-end test covers pointnet2_snn/ann.
Next (user, laptop GPU): python scripts/a4_memcheck.py; then pick batch/N; then smoke and full run.
A4 memcheck (results/a4/memcheck.json, RTX 4050 Laptop 6 GB): every setting fits. N=16384 batch 4: SNN 3.07 GB peak, 1.11 s/train step; ANN 1.85 GB, 0.99 s/step. Step time barely changes with batch or N, so the cost is likely the per-forward geometry (FPS python loop, chunked cdist/topk), not the MLPs. Chosen: N=16384, batch 4, 12 epochs (SPEC asked for 16384 if it fits). Estimated ~10 min/epoch -> ~2 h per run, ~12 h for 2 models x 3 seeds. Possible later speed-up: profile and vectorise the geometry.

### A4 quick run — 2026-12-14
Run: PointNet2SNN (train_T=1, infer_T=4), seed 0, 6 epochs, every 3rd training scan, batch 4, N=16384, RTX 4050 Laptop. Train 27.5 min (total incl. test ~29 min). Checkpoint runs/a4quick_pointnet2_snn_s0/best.pt (best val epoch 5, val mIoU 0.593).
Key numbers (results/a4quick/a4quick_pointnet2_snn_s0.json; test = seq 02, 500 scans, sampled points):
- test mIoU 0.572; IoU drivable 0.674, static 0.903, dynamic 0.138
- vs A3 PointwiseSNN (results/a3/summary.json, 3 seeds, 8 epochs, all scans): mIoU 0.559, dynamic 0.113 -> A4 quick is +0.013 mIoU and +0.025 dynamic IoU with 1 seed, 6 epochs, 1/3 of the scans. Dynamic IoU is still low: a single-sweep model cannot see motion (as A3).
- mean firing rate 0.348 (A3 PointwiseSNN 0.225)
- energy per frame (A1 meter, one test frame, T=4): SNN 18,112 uJ ops / 47,490 uJ with memory; its ANN twin 11,301 / 23,585 uJ -> SNN/ANN = 1.60 (ops), 2.01 (with memory). That is ~21x the A3 PointwiseSNN's 2,233 uJ with memory: PointNet++ is a much bigger network per frame.
- latency 702 ms/frame on the GPU (batch 1; geometry in python, not optimised; not the target metric)
Note: the SNN costs 2x its twin once memory is counted, so energy has to come from feeding fewer points (A5 events) or lower firing, not from spikes alone. Task 2 (go/no-go on ON events) tests exactly that.

### HANDOFF — A5 go/no-go (ON events) — 2026-12-14
Status: DONE — decision **NO-GO** (rule fixed in advance, not tuned).
Run: scripts/gonogo_events.py, checkpoint runs/a4quick_pointnet2_snn_s0/best.pt (trained on full scans, so ON-set accuracy is a lower bound), seq 02, 100 evenly spaced frames, 0.1 m voxels, dataset poses, N cap 16384, eval infer_T=4, A1 EnergyMeter per forward. Unit test tests/v2/test_events.py (static wall + moving blob + moving robot) passes.
Key numbers (results/a5/gonogo_events.json, figure results/a5/gonogo_events.png):
- energy with memory per frame: full 47,604 uJ, ON only 47,584 uJ -> ratio 1.000 (GO needs <= 0.2). Ops ratio 1.000. Firing rate 0.351 vs 0.350.
- why: per frame 37,737 of 51,894 occupied 0.1 m voxels are ON on average (73%), so the ON set always exceeds the 16,384 cap (100/100 frames fed exactly 16,384 points). OFF voxels 37,722/frame.
- dynamic recall in ON: 0.754 pooled (0.773 mean per frame) -> passes the >= 0.7 half.
- dynamic IoU on the points fed: full scan 0.153, ON points 0.163 (full-scan predictions restricted to ON voxels: 0.163).
Diagnostic, not part of the decision (results/a5/gonogo_diagnostic.json, scripts/gonogo_diagnose.py, frames 51/253/454): pose alignment works (median nearest-neighbour distance scan t -> t-1 drops from 19.0/6.9/16.9 cm unaligned to 10.1/6.0/8.1 cm aligned), but that residual is about one 0.1 m voxel, so the LiDAR resampling surfaces differently each sweep makes most voxels flip. ON fraction aligned: 0.79/0.59/0.70 at 0.1 m, 0.50/0.31/0.42 at 0.2 m, 0.18/0.08/0.15 at 0.5 m; at 0.1 m it rises with range (e.g. frame 51: 0.72 at 0-10 m, 0.88 at 20-50 m).
Code fact relevant to the rethink: PointNet2SNN's SA levels keep fixed centroid counts (4096/1024/256, min'd with the input size), so energy will not fall in proportion to points fed unless the input is well below 4096.
Next: stop here per the handout. Aditya + paper chat rethink the A5 story before Task 3 (full A4, ~12 h).

## Open question for the paper chat (2026-12-14)
- A5 go/no-go was NO-GO at 0.1 m voxels: 73% of voxels are "new" every sweep (results/a5/gonogo_events.json). Options to discuss (none tried): coarser event voxels (0.5 m gave 8-18% ON on 3 frames, results/a5/gonogo_diagnostic.json), events over k>1 sweeps / persistence, distance-dependent voxels, or a different energy story. Any change to the rule or the voxel size is Aditya's call.

### HANDOFF — A4 energy fixes (exact rewrite, T sweep, 8-bit) — 2026-12-14
Status: DONE up to (not including) the firing-rate penalty, as agreed with the paper chat. No retraining; checkpoint runs/a4quick_pointnet2_snn_s0/best.pt (trained with train_T=1).
1) Inference-T sweep (results/a4/tsweep.json; all 500 test scans of seq 02, same sampled points for every T; energy = A1 meter, 32-bit, mean of 10 scans, blending NOT counted in this file):
- T=1: mIoU 0.550 (drivable 0.653, static 0.879, dynamic 0.119); SNN/twin with memory 0.49; firing 0.310
- T=2: mIoU 0.566 (0.667 / 0.894 / 0.135); SNN/twin 0.99; firing 0.332
- T=4: mIoU 0.573 (0.675 / 0.903 / 0.142); SNN/twin 2.02; firing 0.351
2) Exact rewrite `split_spiking_inputs` (avrlm/models/pointnet2_snn.py): first conv of each block split into a spike part (accumulates every timestep) and a time-invariant analog part (relative xyz, raw intensity, xyz skip; multiplied once per forward and cached); decoder applies the conv to the coarse points' spikes before the 3-NN blend (W @ blend(up) == blend(W @ up)). Same weights, no new parameters. tests/v2/test_split_exact.py: identical outputs at T=1/2/4 and for the ANN twin; after the split only cached layers see analog input. On real scans (results/a4/energy_compare.json "exactness_on_real_scans"): argmax agreement 1.0, max logit difference 0.0, with TF32 off.
3) Energy meter (avrlm/energy.py): parameter-free arithmetic (3-NN blend) now counted via `count_macs` (per timestep for the SNN, once for the twin, one 32-bit operand read per MAC); `report(constants=CONSTANTS_INT8)` prices the same counts at 8 bit (int8 weights/activations, int32 accumulators + membranes, neuron update priced as 32-bit int mult+add; documented in the file). Default 32-bit numbers unchanged for models without a blend.
Key numbers (results/a4/energy_compare.json; 10 test scans; SNN / ANN twin of the same structure, energy with memory per frame):
| variant | T | fp32 SNN uJ | fp32 SNN/twin | int8 SNN uJ | int8 SNN/twin |
|---|---|---|---|---|---|
| original | 4 | 47,978 | 2.03 | 10,318 | 2.67 |
| split | 4 | 21,224 | 1.05 | 6,327 | 1.91 |
| original | 2 | 23,647 | 1.00 | 5,081 | 1.32 |
| split | 2 | 10,366 | 0.51 | 3,096 | 0.94 |
| original | 1 | 11,586 | 0.49 | 2,486 | 0.64 |
| split | 1 | 5,082 | 0.25 | 1,514 | 0.46 |
Twin of the same structure: 23,684 uJ (original) / 20,286 uJ (split, conv-before-blend is exact for the twin too) at fp32; 3,862 / 3,308 uJ at int8.
- SNN analog MACs fall from 3.36 G (results/a4quick) to 0.035 G per frame after the split (energy_compare, split T=1).
- Where the split T=1 SNN's energy goes (computed from energy_compare.json counts x constants): fp32 weight reads 73%, accumulates 12%, membrane accesses 7%; int8 weight reads 61%, membrane accesses 23%, neuron updates 7%.
Caveats for the paper (must appear in the text):
- **Uncounted cost:** geometry (FPS, ball query, 3-NN search, distance matrices), activation reads and max-pooling are not counted for either network. Same for both, so the ratio is fair, but absolute uJ are lower bounds.
- **1-timestep caveat:** at T=1 every spiking layer is a binary-activation layer with a leak that never acts; the saving vs the twin then comes from binary activations + sparsity, not temporal dynamics. Say so; T=1 costs 0.023 mIoU and 0.023 dynamic IoU vs T=4 (tsweep.json).
- **Memory model dominates:** one weight read per synaptic op, no reuse (A1 rule). 61-74% of the split SNN's energy is weight reads; a weight-stationary accelerator would cut both networks' reads. Report sensitivity to this assumption.
- **8-bit = pricing only:** accuracy at int8 is not measured. Numerical sensitivity is real (results/a4/rounding_sensitivity.json, 5 test scans, argmax changes vs full fp32): PyTorch-default TF32 convolutions change 2.8% (T=1) / 1.5% (T=4) of point predictions; TF32 also in matmuls (which moves torch.cdist, i.e. the neighbours picked) changes 9.2% / 5.4%. Overall accuracy is stable despite the flips (results/a4/tsweep_fp32.json, full fp32, all 500 scans: T=1 mIoU 0.550, dynamic 0.119; T=4 mIoU 0.572, dynamic 0.139 vs 0.573 / 0.142 with default TF32 convs in tsweep.json), so the flips are on borderline points. Measure int8 accuracy before claiming it; geometry should stay in fp32.
- tsweep.json: PyTorch default (TF32 convs); tsweep_fp32.json and energy_compare.json: full fp32. tsweep_fp32.json counts the 3-NN blend (SNN/twin 0.49 at T=1, 2.03 at T=4); tsweep.json does not.
Next (paper chat to confirm): firing-rate penalty retrain (~30 min), then the full A4 run with the chosen T.

### HANDOFF — 2026-12-16 plan, step 1 (trained ANN twin) — STOPPED by the plan's rule
Run: PointNet2 ANN twin, quick settings as the SNN (seed 0, 6 epochs, frame stride 3, N 16384, batch 4, bf16 autocast in training), checkpoint runs/a4quick_pointnet2_ann_s0/best.pt; its own test (bf16, results/a4quick/a4quick_pointnet2_ann_s0.json): mIoU 0.650, dynamic 0.300.
Full fp32, same 500 test scans and sampled points (results/a4/twin_compare.json):
| model | mIoU | drivable | static | dynamic |
|---|---|---|---|---|
| ANN twin | 0.651 | 0.733 | 0.919 | 0.301 |
| SNN T=4 | 0.572 | 0.675 | 0.903 | 0.139 |
| SNN T=2 | 0.565 | 0.667 | 0.894 | 0.135 |
| SNN T=1 | 0.550 | 0.653 | 0.879 | 0.119 |
**Stop condition met:** twin is +0.079 mIoU above the SNN at T=4 (rule: stop if > 0.05). Dynamic IoU is 2.2x the SNN's. Steps 2-4 not run; waiting for Aditya / paper chat.
Energy (twin_compare.json, split structure, 10 scans; twin counts are structural): split SNN / trained twin with memory = 0.25 (T=1) / 0.51 (T=2) / 1.05 (T=4) at fp32; 0.46 / 0.94 / 1.91 at int8. Twin split structure exact (max diff 4e-6, TF32 off).
Twin ReLU sparsity: only 54.1% of the twin's synaptic ops have a non-zero input (twin_nonzero_input_fraction_of_macs). Computed from those counts x CONSTANTS (preliminary, for step 3, not a separate results file): a zero-skipping twin would cost 11,018 uJ (fp32) / 1,811 uJ (int8), making split SNN / zero-skip twin 0.46 / 0.94 / 1.93 (fp32, T=1/2/4) and 0.84 / 1.71 / 3.49 (int8).
Validation curves: twin val mIoU 0.646 after epoch 1 and still rising at epoch 6 (0.696); SNN best val 0.593 (runs/a4quick_log.txt).
Tooling added and unit-tested, not yet used on real runs: firing-rate penalty (avrlm/train.py RatePenalty, train.rate_penalty_weight, default off; tests/v2/test_rate_penalty.py), weight-reuse option report(weight_reads_per_op=...) and nonzero_input_ops in avrlm/energy.py (tests in test_split_exact.py), simulated int8 PTQ avrlm/quant.py (tests/v2/test_quant.py).

### 2026-12-16 plan v2 (paper chat): init-from-twin, multi-level spikes, distillation
New tooling (unit-tested, all off by default): train.init_from (load the trained twin into the SNN; only LIF buffers missing, checked), MultiLevelLeaky (0..3 spikes per timestep, levels=1 == snn.Leaky; tests/v2/test_multilevel.py), energy meter counts a spike count c as c accumulates (and c weight reads), distillation loss from a frozen twin (train.distill_weight / distill_temperature / distill_teacher), scripts/a4_eval_variant.py (accuracy at T=1/2/4 in full fp32 on the same 500 scans, split-model energy on the 10 energy scans at 32/8 bit, ratios to the dense and zero-skipping twin, per-point confidence summary; per-point arrays in runs/eval_<name>.npz, not committed).
Baseline SNN through the new script (results/a4/eval_base.json) reproduces earlier numbers: mIoU 0.550 / 0.565 / 0.572 (T=1/2/4), split SNN / twin with memory 0.250 / 0.511 / 1.046 (fp32).
Step 1 — init from twin (run a4ift: SNN fine-tuned from runs/a4quick_pointnet2_ann_s0/best.pt, quick settings; checkpoint runs/a4ift_pointnet2_snn_s0/best.pt; best val mIoU 0.640, results/a4ift/a4ift_pointnet2_snn_s0.json).
Full fp32 (results/a4/eval_ift.json): mIoU 0.586 / 0.600 / 0.607 and dynamic IoU 0.180 / 0.201 / 0.208 at T=1/2/4 (baseline 0.550 / 0.565 / 0.572 and 0.119 / 0.135 / 0.139). Energy with memory, split SNN / twin: fp32 0.250 / 0.517 / 1.059, int8 0.457 / 0.944 / 1.930; vs zero-skipping twin fp32 0.460 / 0.951 / 1.949, int8 0.834 / 1.724 / 3.525. Firing 0.307 / 0.333 / 0.351. Gap to the twin (0.651) at T=4: 0.044.
Step 2 — multi-level spikes (run a4ml: spike_levels 3, init from runs/a4ift_pointnet2_snn_s0/best.pt, quick settings; best val 0.676; results/a4ml/a4ml_pointnet2_snn_s0.json). Full fp32 (results/a4/eval_ml.json): mIoU 0.625 / 0.636 / 0.637, dynamic 0.271 / 0.280 / 0.276 (T=1/2/4); mean spike count per neuron per step 0.478 / 0.551 / 0.594; split SNN / twin with memory fp32 0.386 / 0.847 / 1.788, int8 0.648 / 1.407 / 2.953.
Step 3 — distillation from the frozen twin, multi-level, init from the a4ml checkpoint. Two settings, chosen on val only: weight 0.5 / temperature 2 (best val 0.6868, results/a4kd_w05_t2/) vs weight 0.8 / temperature 4 (best val 0.6835, results/a4kd_w08_t4/) -> 0.5 / 2. Full fp32 (results/a4/eval_kd.json): mIoU 0.648 / 0.652 / 0.649, dynamic 0.295 / 0.294 / 0.283; split SNN / twin with memory fp32 0.387 / 0.846 / 1.794, int8 0.650 / 1.407 / 2.963.
Step 4 — table (results/a4/table_v2.json; a markdown copy results/a4/table_v2.md is git-ignored; built by scripts/a4_table.py from the eval_*.json files and twin_compare.json). Headline: multi-level + distillation at T=1 reaches mIoU 0.648 vs the twin's 0.651 and dynamic IoU 0.295 vs 0.301, at 0.387x the dense twin's energy with memory at 32 bit and 0.650x at 8 bit. Against a zero-skipping twin it is 0.713x at 32 bit but 1.186x at 8 bit (the SNN loses there).
Caveats: one seed, quick settings (6 epochs, every 3rd scan), single test sequence; the twin itself is the quick run. T=1 = binary/graded activations with no temporal dynamics (see the earlier caveat). Multi-level spikes raise the spike count to 0.48 per neuron per step at T=1 (binary 0.31), so they buy accuracy with energy; T>1 is never cheaper than the twin at 8 bit. The 8-bit column is still pricing only (int8 accuracy not measured). Geometry not counted for either network.
Per-point confidence: summaries in each eval_*.json ("confidence"), per-point arrays in runs/eval_<name>.npz for the cascade (not committed).

### A6.1 — foveation on saved predictions (paper chat, 2026-12-21)
Code: avrlm/mapping/foveation.py (50 cm base grid; near-zone parents (centre <= 10 m) refined to 10x10 5 cm sub-cells from the shared origin; policies semantic / uncertainty / nearest / random / oracle under a budget = fraction of occupied near parents), scripts/a6_foveation.py (prepare / run / merge, CPU only), tests/v2/test_foveation.py (shared-origin nesting incl. 10 m and cell edges, per-parent near-zone membership, semantic policy refines the moving object first, budget 1.0 == all).
Setup: predictions at T=1 from runs/eval_kd.npz (final SNN: init-from-twin + multi-level + distillation, seed 0) and runs/eval_base.npz; sampled points reproduced exactly (label agreement 1.0); every 5th test scan of seq 02 (100 scans). Reference map = all valid points with ground-truth labels at 5 cm in the near zone; predicted map = the 16,384 sampled points with model labels. Semantic policy = most predicted-moving points first, then low-confidence (< 0.7), then density.
Key numbers (results/a6/foveation.json, figure results/a6/foveation.png; kd model; near zone; pooled over 100 scans):
- height MAE on moving-object cells: no refinement 37.4 cm, refine all (v1) 31.6 cm. Semantic policy at budget 0.1 (370 of 2,110 fine cells per scan, 18%): 32.4 cm = 86% of the full improvement; nearest-first at 0.1: 35.4 cm (34%); random: 36.6 cm; oracle (true moving points): 31.6 cm at 0.1.
- obstacle (static + dynamic) height MAE: 55.6 cm none -> 43.7 cm all; semantic at 0.2 gives 50.6 cm (42% of the gain): the semantic signal targets moving objects, not static structure.
- cell labels are unaffected by refinement (label accuracy 0.896-0.898, moving-object cell IoU 0.308-0.314 for every policy and budget): labels are limited by the network, not by cell size.
Caveats: absolute height errors are large because the predicted map uses only the 16,384 sampled points (the reference uses all ~68k); one seed; 100 scans; no network energy in this result (same network for every policy), the saving is in fine cells stored and map work. Figure's left panel y-range is tiny (0.308-0.314): read it as "no effect".
Next: A6.2 gated updates (recompute only changed 50 cm cells across frames; needs a GPU run with the network on changed regions only, for Claude Code).

### 2026-12-22 — 3 seeds of the final pipeline (T=1, full fp32)
Seeds 1 and 2 trained with the same quick settings and val-chosen distillation (w 0.5, T 2): twin, init from twin, multi-level, distillation (results/a4quick, a4ift, a4ml, a4kd_w05_t2 *_s1/_s2.json; chain scripts/overnight_seeds.sh). Evaluated with scripts/a4_twin_eval.py and scripts/a4_eval_variant.py --ts 1 against the twin of the same seed; combined by scripts/a4_seeds.py.
Key numbers (results/a4/seeds_T1.json, mean +- std over seeds 0/1/2, 500 test scans):
- final SNN mIoU 0.640 +- 0.010 (0.648 / 0.644 / 0.629), dynamic IoU 0.283 +- 0.012
- ANN twin mIoU 0.651 +- 0.007 (0.651 / 0.659 / 0.645), dynamic IoU 0.300 +- 0.014; twin - SNN = 0.011 +- 0.007 mIoU
- spike count per neuron per step 0.480 +- 0.002
- split SNN / twin energy with memory: 0.389 +- 0.001 (32 bit), 0.651 +- 0.002 (8 bit); vs zero-skipping twin 0.717 +- 0.004 (32 bit), 1.192 +- 0.005 (8 bit)
So the seed-0 "tie" was the good end: on average the SNN is 0.011 mIoU below the twin at 0.39x its energy (32 bit); against a zero-skipping 8-bit twin it costs 19% more.

### 2026-12-22 — Steps 2-4: firing penalty, 8-bit accuracy, weight reuse (seed 0, T=1)
Chain: scripts/steps234.sh (penalty sweep scripts/a4_penalty_sweep.py, scripts/a4_int8_eval.py, scripts/a4_weight_reuse.py).
- Firing penalty (results/a4/penalty_choice.json): rule fixed in advance = largest weight with best val mIoU >= 0.6868 - 0.01, ascending, stop at first failure. w=0.05: best val mIoU 0.649 (needed 0.677), train firing rate 0.135 spikes/neuron/step in the last epoch (unpenalised 0.480 on test, results/a4/seeds_T1.json). FAILED -> no penalised model chosen; 0.2 and 0.5 not run. Not evaluated on test.
- 8-bit post-training quantisation, geometry fp32, 20 val scans calibration, 500 test scans (results/a4/int8.json): final SNN 0.648 -> 0.630 mIoU (drop 0.018; dynamic 0.295 -> 0.274); twin 0.651 -> 0.628 (drop 0.023; dynamic 0.301 -> 0.289). 4.5% / 4.3% of predictions change.
- Weight reuse, energy SNN / twin with memory (results/a4/weight_reuse.json), reads per op 1, 1/4, 1/16, 1/64:
  32 bit vs twin 0.387, 0.268, 0.210, 0.192; vs zero-skip twin 0.713, 0.493, 0.386, 0.352
  8 bit  vs twin 0.650, 0.760, 0.870, 0.920; vs zero-skip twin 1.186, 1.365, 1.536, 1.613
So at 32 bit more weight reuse widens the SNN advantage, while at 8 bit it erodes it (cause not yet broken down per term; likely the SNN membrane-access cost, which reuse does not reduce): with 1/64 reuse the SNN is only 8% below a dense 8-bit twin and 61% above a zero-skipping one.
Open for Cowork: penalty with smaller weight (e.g. 0.01) or on fewer layers is a new choice, not run.

### 2026-12-22 — Step 1 (plan of 12-22): membrane accounting at T=1 + energy by part
avrlm/energy.py: report(..., membrane_in_register=False). True (only valid at T=1, raises otherwise): the membrane is reset every frame and used once, so no membrane SRAM read/write is priced; the neuron update itself still is. Default stays the conservative accounting. totals["parts_pJ"] splits both energies with memory into mac, ac, neuron_update, weight_reads, membrane_sram, parameter_free (tests/v2/test_q2_membrane.py: parts sum to the totals). Script scripts/a4_energy_parts.py, 3 seeds, final SNN vs same-seed twin, 10 energy scans.
Key numbers (results/a4/energy_parts.json, snn_3seed_summary, mean over seeds 0/1/2, std <= 0.003):
- 32 bit, reuse 1: /twin 0.388 (membrane SRAM) vs 0.371 (register); /zero-skip twin 0.717 vs 0.685
- 8 bit,  reuse 1: /twin 0.651 vs 0.545; /zero-skip twin 1.192 vs 0.997
- 8 bit,  reuse 1/64: /twin 0.921 vs 0.432; /zero-skip twin 1.617 vs 0.758
Energy shares, seed 0, reuse 1, membrane SRAM (same file, rows snn_s0): 32 bit SNN = weight reads 77.0%, accumulates 13.5%, membrane 4.5%, neuron updates 2.1%, MACs (geometry) 2.0%, blend 1.1%; twin = weight reads 51.9%, MACs 47.7%. 8 bit SNN = weight reads 70.4%, membrane 16.3%, accumulates 5.5%, neuron updates 5.2%.
So the earlier guess holds: the membrane traffic is what erodes the 8-bit win under weight reuse. If the membrane stays in a register (valid at T=1), the SNN breaks even with the zero-skipping 8-bit twin at reuse 1 (0.997) and is 24% below it at 1/64 reuse; with SRAM membranes it is 19-62% above it.

### 2026-12-23 — Step 2 (plan of 12-22): fair 2-bit ANN twin, 3 seeds, and the framing decision
Twin with every hidden ReLU replaced by a learned-step 2-bit activation, values 0..3 (LSQAct), init from the trained twin of the same seed, distillation from it (w 0.5, T 2), 6 quick epochs. Seed 0 was within 0.01 of the SNN, so seeds 1 and 2 were run (rule fixed in advance). Pricing: a value c costs c accumulates and c weight reads, exactly like a spike count of c; no neuron state. Energy uses 8-bit or 32-bit weight prices; accuracy is with fp32 weights (no 8-bit weight test of this network yet).
Accuracy, 500 test scans, T=1, fp32 (results/a4/eval_q2_s{0,1,2}.json; SNN and twin from results/a4/seeds_T1.json), mean +- std over 3 seeds:
- 2-bit ANN mIoU 0.648 +- 0.001 (0.648 / 0.647 / 0.649), dynamic IoU 0.304 +- 0.005
- final SNN 0.640 +- 0.010, dynamic 0.283 +- 0.012; full twin 0.651 +- 0.007, dynamic 0.300 +- 0.014
Energy with memory over the same-seed twin, reuse 1 (results/a4/energy_parts.json, mean of 3 seeds):
- 32 bit: 2-bit ANN 0.312; SNN 0.371 (membrane in register) / 0.388 (membrane SRAM)
- 8 bit: 2-bit ANN 0.439; SNN 0.545 / 0.651. Against the zero-skipping twin: 2-bit ANN 0.803; SNN 0.997 / 1.192
- 2-bit ANN without zero-skipping (a weight read for every op): 0.575 (32 bit), 0.843 (8 bit) of the dense twin
FRAMING DECISION (agreed by Aditya on 12-22, condition now met): the 2-bit ANN matches the SNN in accuracy (mean 0.007 higher, within seed spread) and costs less in every accounting above. So the paper does not claim that spiking itself beats a good low-bit network. The savings come from low-bit, mostly-zero activations. The novelty rests on the map side: spike-driven foveation and gated updates. The 2-bit network is reported next to the SNN in the main table.

### 2026-12-23 — A6.1b spike-driven foveation: rules fixed BEFORE any spike result (Cowork, 2026-12-23)
Correction: A6.1 has no spike policy. Its "semantic" policy uses predicted labels and confidence, so "spike-driven" (framing decision of 12-23) is so far untested. No spike-density number existed when this was written.
Metric: G(policy, B) = fraction of the refine-all moving-object height gain recovered = (MAE at budget 0 - MAE at B) / (MAE at 0 - MAE at 1.0), height_mae_dynamic_m, same scans as A6.1 (every 5th test scan), each seed on its own network's map, mean over seeds 0/1/2, at budgets B = 0.1 and 0.2.
Title rule (points = percentage points of G):
- "spike-driven" only if spike_density is within 10 points of semantic AND at least 10 points better than nearest;
- if the 2-bit ANN's activation density is within 5 points of spike_density: "activation-guided";
- otherwise "network-guided".
How Claude Code reads the open details (also fixed now): every condition must hold at BOTH budgets; the 2-bit condition is only looked at if spike_density passes, and counts as met when the 2-bit value is no more than 5 points below spike_density (higher also counts).
Policy: SPEC A6 spike_density = rank near-zone 50 cm cells by the mean spike count of their points, highest first (ties: more points first). Two sources: last FP layer = mean over channels of the last LIF of the last FP block, one value per point; last SA layer = the same for the last SA block's 256 pooled centroids, carried to points by the network's own 3-NN inverse-distance rule. The source is chosen on VALIDATION only: higher mean of G(0.1) and G(0.2) over the 3 SNN seeds; the 2-bit ANN then uses the same source, with its activation level 0..3 in place of the spike count. T=1.
A6.2 gated updates at 50 cm (after A6.1b): run the network on changed cells + 1 m margin, internal point counts scaled to the input. Drop if, vs recompute-all, moving-object cell IoU falls by > 0.02, or moving-object height MAE rises by > 2 cm, or the updated fraction is > 50%.
Full-length runs approved by Cowork, after A6.1b: one overnight job, one seed each of the twin, the 2-bit ANN and the final SNN pipeline.

### 2026-12-23 — AIT credit approved (updates "permission requested 2026-12-12")
Aditya reports that Clemens Hofbauer replied: AIT's name may be used, with this wording (spelling checked against results/a2/slamlab_vs_dataset.json; use it word for word in the paper and the app):
"We thank Clemens Hofbauer (AIT Austrian Institute of Technology) for running SLAMLab on SemanticPOSS sequences 00 and 02."
The summary comparison (results/a2/slamlab_vs_dataset.json) may be quoted with this credit. The SLAMLab trajectories themselves stay out of the repo and the app.

### 2026-12-23 — A4.13 step 3: relative firing penalty as a validation curve (seed 0 only)
Relative target: each layer 20% below its unpenalised rate. Same start, distillation and 6 epochs for all four weights. Source: results/a4/penalty_curve.json.
| weight | best val mIoU | val firing rate | within 0.01 of the unpenalised val score (>= 0.6768) |
|---|---|---|---|
| 0 (control) | 0.6899 | 0.595 | yes |
| 0.01 | 0.6774 | 0.476 | yes (margin 0.0006) |
| 0.02 | 0.6743 | 0.486 | no |
| 0.05 | 0.6711 | 0.469 | no |
Chosen by the fixed rule (largest weight that passes): 0.01. Larger weights cost accuracy and remove almost no more spikes, because the penalty stops pushing at the 20% target.
Test at T=1 (results/a4/eval_rpr.json, results/a4/int8_rpr.json; before = seed 0 of results/a4/seeds_T1.json and int8.json): mIoU 0.648 -> 0.642, dynamic 0.295 -> 0.275; 8-bit weights 0.630 -> 0.622.
Energy, seed 0, 10 scans, membrane in SRAM / in register (results/a4/energy_parts.json), ratio to the dense twin unless stated:
| | before | with penalty | 2-bit ANN |
|---|---|---|---|
| spikes per neuron | 0.480 | 0.339 | - |
| 32-bit | 0.388 / 0.371 | 0.301 / 0.283 | 0.306 |
| 8-bit | 0.651 / 0.544 | 0.528 / 0.422 | 0.431 |
| 8-bit vs zero-skip twin | 1.188 / 0.994 | 0.964 / 0.770 | 0.787 |
| 8-bit, weight reuse 1/64 | 0.921 / 0.432 | 0.871 / 0.382 | 0.243 |
Reading: the penalty removes 29% of test spikes and about 19-22% of energy without weight reuse, for 0.006 mIoU and 0.020 dynamic IoU on this seed. It brings the SNN level with the 2-bit ANN on energy only without weight reuse; with reuse 1/64 the 2-bit ANN stays clearly cheaper, and it is also more accurate (0.648 over 3 seeds). The framing decision (novelty on the map side) stands. One seed: do not quote as a 3-seed result.
Correction: foveation "86%" of the refine-all height gain (semantic, budget 0.1, kd model) is 87.3% from the unrounded values in results/a6/foveation.json.

### 2026-12-23 — A6.1b result: VERDICT "network-guided" (rule fixed beforehand in 92574e8)
Source: results/a6/foveation_spikes.json (test, 100 scans, T=1). Layer chosen on validation: last SA block (score 0.193 vs 0.006 for last FP; results/a6/spike_source_val.json). The runs reproduce the saved evaluations (labels and predictions 100% identical).
G = share of the refine-all moving-object height gain recovered, mean +- std over 3 seeds:
| policy | SNN, B=0.1 | SNN, B=0.2 | 2-bit ANN, B=0.1 | 2-bit ANN, B=0.2 |
|---|---|---|---|---|
| semantic (labels + confidence) | 0.882 +- 0.008 | 0.930 +- 0.016 | 0.847 +- 0.020 | 0.917 +- 0.010 |
| uncertainty | 0.714 +- 0.041 | 0.834 +- 0.019 | 0.653 +- 0.004 | 0.796 +- 0.021 |
| nearest | 0.338 | 0.449 | 0.338 | 0.449 |
| random | 0.089 +- 0.015 | 0.220 +- 0.042 | 0.111 +- 0.028 | 0.174 +- 0.025 |
| spike / activation density | 0.068 +- 0.021 | 0.143 +- 0.020 | 0.083 +- 0.033 | 0.140 +- 0.035 |
Rule: spike_density needed to be within 0.10 of semantic and at least 0.10 above nearest. It fails both, at both budgets, and is no better than random. So the claim is "network-guided", not "spike-driven" or "activation-guided". The 3-seed semantic result (0.88 at budget 0.1) confirms A6.1 and holds for both networks.
Why (post-hoc check, not used for any choice; results/a6/spike_by_class.json): within 10 m, moving points get the lowest mean spike count of the three classes in every network, layer and split checked. High spike density marks static structure, not movers. Ranking by FEWEST spikes would be a new, post-hoc policy: not run, not to be claimed without a fresh pre-registered test.
Title and SPEC/CLAUDE.md wording not changed yet: waiting for Aditya and Cowork.

### 2026-12-24 — Decisions from Aditya and Cowork
- Venue: IJCNN 2027, submission deadline 31 January 2027, decision 15 March. Fallback: AICAS 2027 (13 April). Freeze date for results: 12 January.
- Title is now "Where to Look Closer: Network-Guided Variable-Resolution 2.5D LiDAR Mapping for Energy-Constrained Ground Robots" (SPEC.md, CLAUDE.md). This is the outcome of the rule fixed in 92574e8 before any spike result (result: 590bdee).
- The SNN and the 2-bit ANN are presented as two low-energy options under one accounting. Spike density is reported as a main, negative finding: at budget 0.1 "no better than random" (0.068 +- 0.021 vs 0.089 +- 0.015, results/a6/foveation_spikes.json), not "worse than random". No "fewest spikes first" policy.
- Final SNN: without the firing penalty, because refinement depends on moving-object labels and weight 0.01 cost 0.020 dynamic IoU. This choice was made AFTER seeing the seed-0 test numbers (say so in the paper). Weight 0.01 is reported as a one-seed trade-off point.
- Lens is phase A10. Lens and gated updates (A6.2) wait until after 31 January. A7 comes first.
- IJCNN is double-blind: leave the AIT credit out of the submitted PDF; use the approved line in the final version.
- A7 code and protocol arrived in d3e5404 and were reviewed before any run.

### 2026-12-24 — A7 review by Claude Code, BEFORE any A7 number (no rule changed)
Checked and fine: layer sizes, radii and 3-NN rule in perfect_signals match configs/a4_pointnet2.yaml and SpikeTap; all checkpoints and teachers for seeds 0/1/2 exist; the attention hook reads the last FP block's spikes, and training is at T=1 so no timestep is missed. 116 tests pass (115 in parallel parts; the 100 ms timing test failed while other programs used the CPU and passed alone on the idle PC).
Points for Aditya and Cowork:
1. A7.1: the probe set depends on the map (d_true < 1 m OR d_map < 1 m), so policies are averaged over different cells. To be measured on val next to the fixed definition; must be settled before the test run.
2. A7.2: teach_test takes mIoU changes from the training files, which are at T=4; the maps and the paper use T=1.
3. A7.2: taught networks get 6 more epochs than the network they are compared with. The weight-0 control of A4.13 (runs/a4rpr_w000, seed 0) has the same extra epochs and could separate the two effects.
4. A7.2: training logs also print the test score, so they are read with those lines filtered out until step 3.

### 2026-12-24 — A7.1 and A7.0 on VALIDATION (40 scans; not a paper result, test not run)
Sanity check passed: heights of semantic and nearest equal results/a6/spike_source_val.json exactly (max difference 0.0).
A7.1 (results/a7/clearance_val.json, SNN, 3-seed mean): refine-all lowers clearance error from 27.3 to 19.9 cm (7.4 cm). Share recovered at budget 0.1: semantic 0.995, uncertainty 0.539, spike density 0.131, random 0.089, nearest 0.072. The coded rule says "supported" on val.
Review point 1 settled by numbers: error is zero outside the probes, so clearance_mae_m x probes is the summed error over the same drivable cells for every policy. Semantic at 0.1 recovers 0.995 that way too, nearest 0.094: same conclusion on val. Proposal: keep the fixed definition for the verdict, report both.
To keep in mind for the paper:
- The interval for the refine-all gain includes zero on val (-2.3 to 10.2 cm; only 4 blocks of 10 scans).
- Semantic is favoured by construction: the measure only reads cells the map calls moving, and semantic refines predicted-moving cells first. Say so next to the number.
- After refining, the map blocks 0.15 m2 per scan where the true moving area is 0.41 m2, and outline miss stays at 25 cm: missed movers, not cell size, are most of the remaining error.
A7.0 (results/a7/resolution_val.json), G when a layer's points carry the TRUE moving label, budgets 0.1 / 0.2: last SA block 0.519 / 0.707 (own) and 0.550 / 0.723 (group), nearest 0.251 / 0.336. On val the layer could have pointed at the right cells, so the spike result is not only a resolution limit. Test decides.

### 2026-12-24 — A7 validation, second part (40 scans; test not run yet)
- Rerun of A7.1 val gives identical results; with the interval rule (dated note 5) the val verdict becomes "improvement not resolved on this sequence" (gain 7.4 cm, 95% interval -2.3 to 10.2 cm; results/a7/clearance_val.json).
- True labels on the sampled points (results/a7/truelabel_val.json), all cells refined: clearance error 5.2 cm (network labels: 19.9), outline miss 4.6 cm (24.9), blocked area 0.147 m2 (0.15), true area 0.413 m2.
  CORRECTION of my earlier note: the small blocked area comes from sampling, not from missed movers (true labels give the same area). Label errors do explain most of the remaining clearance error and outline miss.
- Six blocks (results/a7/blocks_val.json; reproduces spike_source_val.json exactly). G at 0.1 / 0.2 and AUC (moving vs other points within 10 m), 3-seed means:
| block | SNN G | SNN AUC | 2-bit G | 2-bit AUC |
|---|---|---|---|---|
| SA1 | 0.536 / 0.866 | 0.647 | 0.468 / 0.772 | 0.595 |
| SA2 | 0.036 / 0.047 | 0.142 | 0.045 / 0.125 | 0.193 |
| SA3 | 0.141 / 0.245 | 0.260 | 0.087 / 0.179 | 0.246 |
| FP1 | 0.014 / 0.040 | 0.432 | 0.011 / 0.063 | 0.594 |
| FP2 | 0.074 / 0.207 | 0.695 | 0.000 / 0.020 | 0.617 |
| FP3 | 0.004 / 0.007 | 0.198 | 0.000 / 0.001 | 0.290 |
Nearest 0.251 / 0.336, semantic 0.847 / 0.894 (SNN). SA1 passes the rule and is tested once. SA2, SA3 and FP3 are clearly inverted (AUC well below 0.5): moving points are quieter there.
- Open question before any claim: SA1 sees only local shape and intensity, so its spikes may just mark tall or dense spots. A non-neural control (rank cells by height or point count) would tell. Not run; needs a rule from Aditya and Cowork.

### 2026-12-24 — A7 TEST results (each run once, 100 scans of sequence 02, T=1, 3 seeds)
Sanity: heights of semantic, uncertainty and nearest equal results/a6/foveation_spikes.json (max difference 0.0).
**A7.1 free space — VERDICT: not supported** (coded label "detail does not improve free space"; results/a7/clearance_test.json). Refine-all lowers clearance error from 33.4 to 30.3 cm: 3.1 cm for the SNN (95% interval 1.8 to 4.4), 3.4 cm for the 2-bit ANN (1.5 to 4.9). The gain is real but below the 5 cm bar fixed beforehand (val had 7.4 cm). By the rule the paper says so and keeps the height result with its size in cm.
- The unsafe share goes UP with detail: 13.8% -> 17.7% (SNN), 14.4% -> 19.3% (2-bit): the coarse map is safer because it blocks whole cells. Report this.
- Shares: semantic 1.00, uncertainty 0.48, nearest 0.00 at budget 0.1 (favoured by construction, dated note 4). On the same cells the policies' shares are unstable (uncertainty -0.99), because the summed gain is small; do not quote them as a ranking.
- True labels on the sampled points (results/a7/truelabel_test.json), all refined: 8.1 cm, outline miss 5.0 cm, against 30.3 and 29.1 cm with network labels. Label errors dominate, not cell size. Blocked area 0.12 vs true 0.36 m2 also with true labels: sampling.
**A7.0 layer resolution** (results/a7/resolution_test.json): last SA block with the TRUE label reaches G 0.633 / 0.799 (own), nearest 0.338 / 0.449: at least 10 points above, so the layer could have worked and the A6.1b result stands. Its cap also lies more than 10 points below semantic (0.882 / 0.930), so "within 10 points of semantic" could not have been met with it (say so). Spike density there (0.068 / 0.143, A6.1b) is far below the cap and below nearest.
**A7.3 first layer, SA1** (later test on the same sequence, block chosen on val; results/a7/blocks_test.json):
| | B=0.1 | B=0.2 |
|---|---|---|
| SNN spikes, SA1 | 0.496 +- 0.020 | 0.755 +- 0.014 |
| 2-bit activation, SA1 | 0.504 +- 0.020 | 0.773 +- 0.018 |
| nearest | 0.338 | 0.449 |
| semantic (SNN) | 0.882 | 0.930 |
Condition (a) 10 points above nearest: met. Condition (b) within 10 points of semantic: not met. Same for the 2-bit ANN. So by the rule fixed in f3c6202: first-layer ACTIVITY (not spikes in particular) carries a usable signal, weaker than the network's output. Title unchanged.
Open: a non-neural control (height, point count) for SA1 is needed before calling this learned.

### 2026-12-24 — A7 step 3a setup (SemanticKITTI), before any training
- Data: 2,330 scans (every 10th of 00-10, 408 of sequence 08), 4.58 GB by range requests, CRC-checked (scripts/get_semkitti.py). Remap approved (configs/remap_semkitti.yaml); ignored labels 0, 1, 52, 99 as in the official mapping.
- Intensity: KITTI 0-0.99, SemanticPOSS 1-255. The scale is now a dataset setting (sampling.intensity_scale: 1 and 255), applied in one function (avrlm.train.network_input). Only the range is matched, nothing else is normalised.
- For the paper: "moving" differs. SemanticKITTI calls an object moving if it moved at any time while observed; our SemanticPOSS rule needs motion around the scan plus a minimum track length. A car waiting at a light can count as moving there. Sidewalk and terrain are drivable, because SemanticPOSS has one ground class.
- Recipe: five stages per seed as on SemanticPOSS (twin, SNN from twin, 3 levels, distillation, 2-bit ANN), about 3.5-4 h per seed (scripts/a7_semkitti_seed.sh).

### 2026-12-24 — A7 step 2, `teach` (seed 0, validation only): GO, weight 1.0
Source: results/a7/teach_val.json (T=1; mIoU on 199 val scans, G on every 5th of them; budgets 0.1 / 0.2). Rule: val mIoU within 0.01 of the unmodified SNN (0.6756) and spike density at least 10 points above nearest at both budgets.
| attention loss weight | val mIoU | val dynamic IoU | G spike density | G semantic (same network) | passes |
|---|---|---|---|---|---|
| 0.1 | 0.6745 | 0.360 | 0.892 / 0.960 | 0.927 / 0.956 | yes |
| 0.3 | 0.6732 | 0.358 | 0.913 / 0.983 | 0.908 / 0.936 | yes |
| 1.0 | 0.6737 | 0.365 | 0.954 / 0.983 | 0.904 / 0.935 | yes, chosen (highest mean G) |
| 0 (control, same extra training) | 0.6773 | 0.365 | 0.000 / 0.000 | 0.881 / 0.900 | no |
Nearest: 0.251 / 0.336. The control shows that the loss, not the extra training, makes the spikes point at moving objects.
Limits: one seed, validation scans, last FP block only. The loss is trained with the true moving labels, so the spikes become a second supervised detector; this is not something spikes do by themselves. The 2-bit ANN needs the same loss before anything is said about spikes in particular.
Run w0.3 hung (WinError 1455) while starting its test evaluation, after training had finished: best.pt (epoch 3) is complete, its results file was rebuilt from the log and marked "recovered", without test numbers. Cause fixed: training workers are now closed before the test evaluation (avrlm/train.py).
Step 5 (controls, seeds, `teach-test` once) is now allowed, last in the order. No test number of these runs was read.

### 2026-12-24 — A7 step 1, simple controls: a hand-written rule beats first-block activity
Sources: results/a7/controls_val.json, results/a7/controls_test.json (test run once); network rows from results/a7/blocks_test.json. G on test, no network used for the controls:
| ranking | 0.05 | 0.1 | 0.2 |
|---|---|---|---|
| semantic (SNN, 3 seeds) | 0.805 | 0.882 | 0.930 |
| point count (best control on val) | 0.566 | 0.754 | 0.882 |
| uncertainty (SNN, 3 seeds) | 0.598 | 0.714 | 0.834 |
| height range | 0.379 | 0.594 | 0.878 |
| SA1 activity (SNN, 3 seeds) | 0.308 | 0.496 | 0.755 |
| max height | 0.221 | 0.458 | 0.699 |
| mean intensity | 0.191 | 0.399 | 0.586 |
| nearest | 0.270 | 0.338 | 0.449 |
Rule (dated note): point count is at least 10 points above SA1 at both budgets, for the SNN (+25.8, +12.7) and the 2-bit ANN (+25.0, +10.9). Verdict: "a hand-written rule does better than first-block activity".
Consequence for the main claim: "nearest" was a weak baseline. Against point count the semantic policy leads by 12.8 points at 0.1 and 4.8 at 0.2 on test; on val 0.778 / 0.914 for point count. Point count must be a baseline in the main table. No claim changed yet: Aditya and Cowork decide.

### 2026-12-24 — A7 step 3a pre-check: go
Source: results/a7/semkitti_precheck.json, results/a7/semkitti_class_stats.json. Sequence 08: 83 of 408 test scans have a moving object within 10 m (rule: at least 50). Scans within 10 m by group: moving vehicles 19, parked vehicles 338, moving people 37, still people 5, moving riders 31, still riders 7. So parked cars outnumber moving ones by far, the hard case for a single scan.
Ignored points within 10 m: SemanticKITTI 2.97% (outliers 0.03%), SemanticPOSS 02 0.46%; 50 cm cells whose highest point is ignored: 2.2% and 0.55%.
Moving points: 0.21% of the labelled training points. Seed 0 started (scripts/a7_semkitti_seed.sh 0, log runs/a7k_seed0.log); each stage has a 2 h limit and is retried, so a hang cannot cost the night.

### 2026-12-24 — A7 step 3a, SemanticKITTI seed 0: gate PASSED (0.175, threshold 0.15)
Source: results/a7/semkitti_gate.json (T=1, all 193 val scans, sampling seed + 2 as in the SemanticPOSS T=1 evaluations; run once).
| network | val mIoU | drivable | static | dynamic |
|---|---|---|---|---|
| SNN (gate) | 0.6483 | 0.866 | 0.904 | 0.175 |
| ANN twin | 0.6652 | 0.876 | 0.916 | 0.204 |
| 2-bit ANN | 0.6716 | 0.873 | 0.916 | 0.226 |
Caution: the margin is small and noisy. The same SNN checkpoint gave dynamic 0.146 during training (T=4, other sampled points, results/a7k_kd/), and epochs varied between 0.077 and 0.146. The gate allows Part B to be judged on 3 seeds; it is not a claim by itself. The 2-bit ANN is above the SNN on all three classes. No test number was read.
Training time seed 0: 3.22 h over five stages (train_minutes in results/a7k_*/).

HANDOFF (2026-12-24, 22:30): PC off for the night, nothing running.
- Next: step 3, first fold. `python scripts/a7_folds.py 00` (CPU), check the fold statistics, commit its configs, then `bash scripts/a7_fold.sh 00` detached with keep-awake (four stages, SNN only: the dated note's step 3 policies need no 2-bit ANN).
- Open with Aditya and Cowork: point count as main baseline, interval for semantic minus point count, place of step 5 in the order.
- Not written yet: KITTI map scoring (Part A/B), fold scoring, step 4 script, hero figure, LaTeX tables; `teach-seeds` / `teach-test` still need the weight-0 controls.

### 2026-12-25 — new plan (A7_PLAN_25DEC.md); section B training queued
- Started 14:11 and stopped a minute later, before the first epoch: the GPU was needed by the other project. No run of section B exists yet.
- Dated note in A7_PROTOCOL.md. The interpolated equal-memory table was recomputed from results/a7/blocks_test.json and controls_test.json and agrees (small differences: semantic 369 instead of 377 cells, uncertainty 992 instead of 984).
- Cowork saw one SemanticKITTI TEST line while reading runs/a7k_seed0.log (2-bit ANN, T=4, mIoU 0.636, dynamic 0.133). Nothing was decided from it.
- To start when the GPU is free: ten runs (scripts/a7_teach_seeds.sh, log runs/a7_seeds.log), about 1 h each, results in results/a7t_w10 and results/a7t_w00. Creating runs/PAUSE holds the queue between two runs. Scoring code for section A comes next; no scoring before the open points of the note are settled.
- Claude Code saw one TEST number by mistake while checking runs/a7t_w10_log.txt (lower-case summary line): taught SNN seed 0, T=4, test mIoU 0.6483. Weight, rules and runs were fixed before; nothing was decided from it. Log filters now ignore case.
- Section A code written (`a7_paper.py memory`, foveation.choose_fine), tested on synthetic data only, not run: `FILL` stays None until open point 1 of the dated note is settled. On val, without computing any G: stopping at the first cell that does not fit uses 98.1% (semantic) and 95.6% (point count) of budget 0.1; passing over it uses 99.8% for both.
- `teach-test` still to be rewritten once open points 2 and 3 are settled; a6_spikes.extract now also saves the moving-class probability (`pdyn`).
- WARNING: commit 125a6e1 (section A code) was pushed with an INCOMPLETE test run. The tests were stopped halfway because the PC was needed; 80 passed, one of three parts was cut off, and the speed test failed on a busy PC. Run the full suite (CPU only, CUDA_VISIBLE_DEVICES=-1) on an idle PC before using this code. `FILL = None` blocks section A until then.
- Cowork agreed to all four scoring changes (A7_PROTOCOL.md, addition of 25 December). Code follows them; not run yet, waiting for the other project to leave the PC.
- Time plan at 4 to 5 GPU hours per evening. Per run, from train_minutes in results/: SNN stages about 24-33, 35-40, 43-48 and 51-71 min, 2-bit about 51-53, taught about 56-59, one SemanticKITTI seed 3.2 h. Estimates, to be corrected as runs finish:
  | evening | section | work |
  |---|---|---|
  | 25 Dec | A, B | A (CPU, minutes); four SNN runs, about 4 h |
  | 26 Dec | B | four 2-bit runs, about 4 h |
  | 27 Dec | B done | last two 2-bit runs, then `teach-test`, report |
  | 28, 29 Dec | C | SemanticKITTI seeds 1 and 2, one per evening |
  | 30 Dec | C done | three taught stages (if B passes its first condition), map scoring |
  | 31 Dec to 3 Jan | D done | one test sequence per evening, about 4 h with its taught stage |
  | 4 to 6 Jan | E | does not fit an evening: the full-length SNN run alone needs about 5 to 6 h; one night or resumable training |
  | to 12 Jan | buffer | about 6 evenings before the freeze |
- 14:24: full suite run on the CPU with the section A code and the agreed rules: 136 passed. This clears the WARNING about commit 125a6e1. Section A and section B not started: waiting for Aditya's word (the other project still has tests to run).

### 2026-12-26 — A7 section A, equal memory: network guidance beats the simple rules
Sources: results/a7/memory_val.json, results/a7/memory_test.json (test once). G at a budget of near FINE cells (100% = 2,110 per scan); every policy used 99.8% of its budget.
| ranking (test, sequence 02) | 0.05 | 0.1 | 0.2 | 0.3 | 0.5 |
|---|---|---|---|---|---|
| oracle (true labels) | 0.847 | 0.954 | 1.000 | 1.000 | 1.000 |
| semantic, SNN (3 seeds) | 0.568 | 0.749 | 0.875 | 0.915 | 0.960 |
| semantic, 2-bit ANN (3 seeds) | 0.545 | 0.743 | 0.841 | 0.882 | 0.948 |
| uncertainty, SNN | 0.346 | 0.531 | 0.699 | 0.796 | 0.925 |
| point count | 0.141 | 0.310 | 0.552 | 0.718 | 0.880 |
| nearest | 0.201 | 0.296 | 0.375 | 0.477 | 0.666 |
| points per fine cell | 0.088 | 0.269 | 0.543 | 0.729 | 0.894 |
| SA1 activity, SNN | 0.121 | 0.249 | 0.455 | 0.596 | 0.814 |
| height range | 0.085 | 0.223 | 0.521 | 0.702 | 0.915 |
| mean intensity | 0.072 | 0.217 | 0.415 | 0.532 | 0.763 |
| maximum height (best on val) | 0.028 | 0.140 | 0.471 | 0.624 | 0.891 |
| random | 0.071 | 0.117 | 0.244 | 0.331 | 0.547 |
| SA3 activity, SNN | 0.027 | 0.079 | 0.157 | 0.234 | 0.368 |
Verdict (rule of 25 December, best control picked on val = maximum height): MET at both budgets. SNN +60.9 points (95% interval 39.8 to 85.1) and +40.4 (15.2 to 73.9); 2-bit ANN +60.3 (41.3 to 81.5) and +37.0 (12.8 to 68.6).
Say with it: against point count, the strongest control on test, the SNN lead is 43.9 and 32.3 points (no interval computed). On val, 40 scans, the lead over maximum height at 0.2 was 13.9 points and its interval included zero. Validation and test disagree on which simple rule is best. SA1 is below point count again.
- Section B: scripts/a7_night.sh (log runs/a7_night.log): ten trainings (three tries each, then skipped), val check, the one test run (scripts/a7_taught.py), then SemanticKITTI seed 1. Creating runs/PAUSE holds it between two trainings.
