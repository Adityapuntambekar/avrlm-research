
---

## v2 RESEARCH UPGRADE (added for Paper A) — read this first in every session

This repo is being upgraded into the code base for a research paper:
**"Where to Look Closer: Spike-Driven Variable-Resolution 2.5D LiDAR Mapping for Energy-Constrained Ground Robots."**

- The plan lives in `docs/v2/SPEC.md` (phases A0–A9, each with acceptance tests).
- Memory between sessions lives in `docs/v2/PROGRESS.md`. **Read its last two entries at the start of every session; write a HANDOFF block at the end.**
- Collaboration rules (must follow):
  1. One phase per session. Start: read this file, the current phase in SPEC.md, last 2 PROGRESS entries — nothing else until needed.
  2. Read narrowly (grep, line ranges). Use a subagent for wide searches. Never print datasets or large logs into context.
  3. Write a short plan into PROGRESS.md "In progress" before coding. Commit after each green test: `git commit -m "A<phase>.<task>: <what>"`.
  4. A phase is done only when all its acceptance checks pass. Never weaken a test to pass it; ask instead.
  5. Every number written to PROGRESS.md cites the results file it came from. Never estimate or invent results.
  6. Training runs > 10 min go through `scripts/launch.py` (logs to `runs/<id>/`, writes `results.json` at the end) so later sessions can read outcomes.
  7. If the session gets long, stop at a clean point, write HANDOFF, commit, and ask the user to open a fresh session.
- Hardware: RTX 4070 **Laptop** GPU (8 GB VRAM), Ryzen 7000, Windows or WSL2. Keep batch sizes and point counts within 8 GB; use `torch.autocast` (bf16/fp16) for ANN runs; SNN runs in fp32 unless a test shows fp16 is stable.
- Honesty rules for the paper (enforced in code review):
  - The old 3-layer per-point model must be called `PointwiseSNN` (legacy), never "PointNet++".
  - Energy numbers only come from `avrlm/energy.py` (A1) and always report per-layer SynOps, MACs, firing rates, timesteps, and the memory-access term alongside pJ.
  - Anything simulated in a dashboard carries a visible "SIMULATED" label.
- Existing v1 code (grid engine, tests, dashboards) must keep passing its tests: run `pytest -q` before every commit.
