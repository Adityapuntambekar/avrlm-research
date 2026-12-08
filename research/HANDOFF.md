# HANDOFF — updated 2026-12-07 21:00 IST — paste this into a new chat to continue

## Project
Two research papers + prototype apps, as one "Neuromorphic Conservation Patrol" system:
- **Paper A — AVRLM v2**: spike-driven variable-resolution 2.5D LiDAR mapping for UGVs (repo: github.com/ProgrammerAdi-369/AVRLM).
  Draft doc: https://claude.ai/artifact/VrCo48HoGDFQ8t48ubx23P — full text, method, energy model, pipeline diagram; ALL results are placeholders tied to build phases A0–A9.
- **Paper B — BASS**: always-on spiking acoustic sentinel for anti-poaching (refocused from the user's "neuromorphic_BASS_integrated_IEEE.docx").
  Draft doc: https://claude.ai/artifact/N76KbCxK9Nc7CUUG9MkS6Y — full text with REAL results (ESC-50, 5-fold CV), Fig. 1 trade-off plot, references (several marked *confirm*).
- **Build pack** (sent as Neuromorphic_Patrol_Build_Pack.zip): README, COLLAB_PROTOCOL, SESSION_PROMPTS, avrlm/SPEC+PROGRESS+CLAUDE_APPEND, bass/SPEC (B0–B7 incl. B0.5) + BOM + CLAUDE + PROGRESS, sentinel-command/SPEC, bass/research/ (frozen code + results CSVs).
- Target venues: IEEE AICAS 2027 (deadline 13 Apr 2027), ACM ICONS 2027 (~Apr), Neuromorphic Computing and Engineering, IEEE Access.
- User hardware: laptop RTX 4070 Laptop GPU (8 GB), Ryzen 7000. Will buy ESP32-S3 + INMP441 + ADXL362 + SX1262 (865 MHz) + INA219.

## Paper B results (source: bass/research/results/bass_summary.csv, bass_cascade_per_fold.csv, bass_watchdog_per_fold.csv)
Mean over 5 test folds. Energy per 5 s decision, ops-only / +memory (45 nm: MAC 4.6 pJ, AC 0.9 pJ, SRAM 5 pJ).
| Task | Model | AUROC | AP | F1 | FA/h proxy | µJ ops | µJ +mem |
|---|---|---|---|---|---|---|---|
| T1 chainsaw | CNN (17.2k params) | 0.979 | 0.58 | 0.46 | 8.8 | 12.36 | 25.79 |
| T1 | SNN direct | 0.946 | 0.38 | 0.31 | 30.9 | 2.58 | 5.99 |
| T1 | SNN delta | 0.891 | 0.20 | 0.14 | 9.6 | 0.21 | 1.08 |
| T1 | Cascade SNN-delta→CNN | 0.915 | 0.55 | 0.48 | 5.5 | 4.08 | 9.15 |
| T2 intrusion | CNN | 0.895 | 0.58 | 0.48 | 34.4 | 12.36 | 25.79 |
| T2 | SNN direct | 0.822 | 0.31 | 0.35 | 105.3 | 2.59 | 6.06 |
| T2 | SNN delta | 0.746 | 0.27 | 0.28 | 98.2 | 0.22 | 1.15 |
| T2 | Cascade | 0.858 | 0.56 | 0.48 | 32.5 | 9.12 | 19.72 |
Cascade trigger rate: T1 31%, T2 72%. Watchdog: healthy flagged 4.6%; dead mic 100%, −40 dB 98%, clipping 92.7%, encoder storm/frozen 100%, saturated neurons 100%, dead neurons 16–24% (weak spot).
Headline: SNN alone is ~58× cheaper (24× with memory) but much less precise; as a trigger in front of the CNN it keeps AP 0.55 vs 0.58 at 3× less energy (T1).

## DONE 2026-12-06: phase B0.5 (SNN architecture study) — results in Paper B Section VI-F
Files: bass/research/results/b05_screen.csv, b05_final_per_fold.csv, b05_final_summary.csv, b05_cascade_per_fold.csv, b05_cascade_summary.csv; code bass/research/bass_lib_b05.py.
- Screen (T2, folds 1-3): the slow "level" channel added to the delta code is what helps; recurrence and spiking conv add little.
- Finalists on all 5 folds, both tasks:
  | Task | Detector | Params | AUROC | AP | µJ ops / +mem |
  |---|---|---|---|---|---|
  | T1 | SNN delta+level (B) | 24.1k | 0.939 | 0.33 | 0.29 / 1.56 |
  | T1 | SNN conv+rec delta+level (F) | 66.5k | 0.931 | 0.31 | 0.84 / 4.69 |
  | T2 | B | 24.1k | 0.800 | 0.36 | 0.25 / 1.35 |
  | T2 | F | 66.5k | 0.805 | 0.34 | 0.54 / 2.71 |
- Cascade (SNN trigger -> CNN): T1 with F trigger AP 0.58 = CNN, FA 5.5/h vs 8.8, CNN woken 18%, 3.06 µJ (4.0x less); with B trigger AP 0.56, 2.52 µJ (4.9x less). T2: 1.5-1.8x less energy at AP 0.56.
- Validation AP does not pick one finalist consistently (B wins T1, F wins T2): both reported; B recommended for the MCU.
- Stand-alone SNN still well below the CNN (0.33-0.36 vs 0.58).

## DONE 2026-12-07: AVRLM phases A0 + A1 — applied on branch `v2-research` in the user's local repo (Desktop/sih_snn_engine/AVRLM), commit a2eba69 on top of GitHub's ba376ac; NOT pushed to GitHub
- PointwiseSNN (honest name; SpikingPointNet alias kept), integration_pipeline loads weights or fails loudly, per-layer EnergyMeter (avrlm/energy.py) wired into all dashboards, 8 new tests (49 total pass).
- Findings with the user's trained snn_weights.pth (md5 ac4f6b04):
  - v1 spike gating skips nothing: 100% of points spike, 100% of touched cells recomputed every frame (50 frames).
  - SNN vs ANN twin per frame (8,192 points): 310.3 vs 332.8 uJ ops (0.93x); 1354.4 vs 694.6 uJ with memory (1.95x MORE); with layer-1 caching 0.67x ops / 1.69x with memory.
  - Hidden input firing rates 0.220 / 0.263 vs break-even 0.163 -> both above break-even.
  - Meaning for Paper A: the v1 row of Table I will show the SNN losing on energy; the paper's case rests on A5 (sparse event input) + A6 (gating on hidden activity) + lower T.
- Next for AVRLM: A2 (SemanticKITTI download). To publish the branch: `git push -u origin v2-research` from Windows.

## Next steps (in order)
1. Paper B polish: redraw Fig. 1 to add the B0.5 detectors and cascades; optional param-matched conv variant (h1=48) on the laptop GPU; per-class false-alarm breakdown.
2. AVRLM: push branch v2-research when ready; start SemanticKITTI download for A2.
3. Start SemanticKITTI download (≈80 GB) → A2–A5.
4. Order BASS hardware (bass/BOM.md) → B1–B5.
5. Sentinel Command S0–S3 in simulation mode (demo for judges).
6. Before submission: verify references marked *confirm*; run a citation check.

## Pending decision from the user
For coding on the AVRLM repo: (1) Claude pushes a `v2-research` branch (needs GitHub write access), or (2) Claude sends changed files as a zip. User chose to do B0.5 first; repo choice not yet answered.

## Working agreement
One phase per Claude Code session; Claude Code writes a HANDOFF block into PROGRESS.md; user pastes it into the paper chat; paper chat updates papers/specs. Never invent numbers; every number cites a results file.
