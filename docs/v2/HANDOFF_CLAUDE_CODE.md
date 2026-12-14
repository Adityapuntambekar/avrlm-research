# Handout for Claude Code — AVRLM Paper A, 14 Dec 2026

You are running on Aditya's Windows laptop (RTX 4050 Laptop GPU, **6 GB**) inside the repo
`~/Desktop/sih_snn_engine/AVRLM`. Aditya has exams until early January and can only spare a few
minutes a day. Work independently, keep him informed in short plain messages, and ask only when a
decision is genuinely his.

## 1. Read first (in this order, nothing else until needed)

1. `CLAUDE.md` (project rules; the "v2 RESEARCH UPGRADE" section applies to every session).
2. `docs/v2/SPEC.md` → section A4 and A5.
3. The last 3 entries of `docs/v2/PROGRESS.md` (A3 HANDOFF, A4 in progress, A4 memcheck note).

## 2. Hard rules

- **Git:** work on branch `v2-research`. Push only to the remote **`mine`**
  (`Adityapuntambekar/avrlm-research`, private). **Never push to `origin`** (a friend's public repo).
  Commit after each green step: `git commit -m "A<phase>.<task>: <what>"`, ending with:
  `Co-Authored-By: Claude <noreply@anthropic.com>`.
- **Never commit** `data/` (SemanticPOSS, licence CC BY-NC-SA), `runs/` (checkpoints), or anything
  from `~/Downloads/04_results` (AIT's SLAMLab output).
- Run `python -m pytest -q` before every commit (currently 69 pass). Never weaken a test to pass it.
- Every number written to PROGRESS.md cites the results file it came from. Never estimate results.
- Windows: use `--workers 2` (4 workers crashed with WinError 1455). Keep the laptop plugged in.
- Energy numbers come only from `avrlm/energy.py` (A1) and always include the memory term.

## 3. Current state (verified 14 Dec)

| Phase | Status | Results |
|---|---|---|
| A0, A1 | Done | `results/a0`, `results/a1` |
| A2 data (SemanticPOSS) | Done. Train 00/01/04/05, test 02, static-only 03; whole-track motion rule | `results/a2/*` |
| A2 SLAMLab check | Done (ATE 0.19–0.26 m vs dataset poses) | `results/a2/slamlab_vs_dataset.json` |
| A3 PointwiseSNN vs twin | Done. mIoU 0.559 vs 0.571; dynamic IoU ~0.11; SNN 1.73× twin energy with memory | `results/a3/summary.json` |
| A4 Spiking PointNet++ | Code + tests done; memcheck done (N=16384, batch 4 fits: 3.1 GB) | `results/a4/memcheck.json` |

Model: `avrlm/models/pointnet2_snn.py` (train_T=1, infer_T=4). Harness: `avrlm/train.py`,
driver `scripts/run_a3.py` (generic: `--tag --config --models --seeds --epochs --frame-stride`).

## 4. Tasks, in order

### Task 1 — Quick A4 run (~40 min GPU)

```
git pull mine v2-research
python -m pytest -q
python scripts/run_a3.py --tag a4quick --config configs/a4_pointnet2.yaml --models pointnet2_snn --seeds 0 --epochs 6 --frame-stride 3 --workers 2
```

Outputs: `results/a4quick/a4quick_pointnet2_snn_s0.json`, checkpoint `runs/a4quick_pointnet2_snn_s0/best.pt`,
log `runs/a4quick_log.txt`. Commit the results JSON + summary (not `runs/`). Add a short PROGRESS
note (test mIoU, per-class IoU, firing rate, energy with memory, train minutes, citing the file).
Compare with A3 (`results/a3/summary.json`), especially dynamic IoU.

### Task 2 — Go/no-go test of the core idea (most important experiment in Paper A)

Question: if the network sees **only what changed** between consecutive sweeps (ON/OFF events),
does firing — and energy with memory — drop a lot, while moving objects are still found?

Write `scripts/gonogo_events.py` + `tests/v2/test_events.py`:

1. For each consecutive pair of test scans (seq 02) `t-1, t`: bring scan `t-1` into scan `t`'s frame
   with the dataset poses (`avrlm.data.kitti_format.read_poses`; relative pose `inv(P_t) @ P_{t-1}`).
2. Voxelise both at 0.1 m (same rule as `sample_points`). **ON points** = points of scan `t` whose
   voxel was empty in aligned `t-1`. (OFF voxels = occupied in `t-1`, empty in `t`; log their count,
   no need to feed them yet.)
3. Run the trained A4 checkpoint (eval mode, infer_T=4) on (a) the normal sampled scan and (b) the
   ON points only (cap at N=16384; if fewer, do not pad: run on what exists).
4. For each, record with `EnergyMeter`: mean firing rate, SNN energy ops and **with memory** per
   frame; plus point count. Also record: recall of ground-truth dynamic points that are inside the
   ON set (how many moving points are "events"), and dynamic IoU on the ON points.
5. Use ~100 evenly spaced test frames. Write `results/a5/gonogo_events.json` and one figure.
6. Unit test on a synthetic pair: a static wall + one moving blob → ON set contains the blob,
   not the wall.

**Decision rule (report it plainly; do not tune to pass):**
- **GO** if, on the ON set, energy with memory per frame is **≤ 1/5** of the full-scan value AND
  ≥ 70% of ground-truth dynamic points fall in the ON set.
- Otherwise **NO-GO**: report the numbers and stop; Aditya and Claude (chat) will rethink the story.

Note in the result that the checkpoint was trained on full scans, not events (so accuracy on the
ON set is a lower bound).

### Task 3 — Full A4 (only when Aditya says so; ~12 h)

```
python scripts/run_a3.py --tag a4 --config configs/a4_pointnet2.yaml --models pointnet2_snn pointnet2_ann --workers 2
```

Resumable (skips finished runs). Afterwards write the A4 HANDOFF in PROGRESS.md (mean ± std over
3 seeds, both models, energy with memory, firing rates).

## 5. When to stop and ask Aditya

- Any change to the motion rule, splits, class mapping, or SPEC acceptance criteria.
- A result that contradicts A3 badly (e.g. A4 mIoU below A3) — report before rerunning.
- Anything that would push outside `mine/v2-research`, or a run longer than ~3 h not listed here.
- If the session gets long: stop at a clean point, write a HANDOFF block in PROGRESS.md, commit.

## 6. How to report to Aditya

One short message per finished task: what ran, the 2–3 key numbers with their results file, and
what's next. No jargon; he's studying for exams.
