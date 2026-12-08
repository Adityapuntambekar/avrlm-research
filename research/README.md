# Neuromorphic Conservation Patrol — research workspace (PRIVATE)

Two papers and their build plans. The AVRLM code itself lives at the repo root (branch `v2-research`).

## Papers (live drafts)
- **Paper A — AVRLM v2:** *Where to Look Closer: Spike-Driven Variable-Resolution 2.5D LiDAR Mapping for Energy-Constrained Ground Robots* — https://claude.ai/artifact/VrCo48HoGDFQ8t48ubx23P
- **Paper B — BASS:** *An Always-On Spiking Acoustic Sentinel for Anti-Poaching with Self-Diagnosing Edge Nodes* — https://claude.ai/artifact/N76KbCxK9Nc7CUUG9MkS6Y
  (Use each doc's Export menu to save Word/PDF/Markdown copies into `research/papers/`.)

## What is here
| Path | Contents |
|---|---|
| `HANDOFF.md` | Where everything stands; paste into a new Claude chat to continue |
| `README_build_pack.md`, `COLLAB_PROTOCOL.md`, `SESSION_PROMPTS.md` | How to work with Claude Code phase by phase |
| `avrlm/` | Paper A build spec (phases A0–A9), progress log, CLAUDE.md appendix |
| `bass/` | Paper B build spec (B0–B7), parts list (BOM), progress log |
| `bass/research/` | Frozen code + results behind Paper B (ESC-50 experiments, B0.5 architecture study, figure) |
| `bass/original_manuscript/` | The original BASS IEEE manuscript |
| `sentinel-command/` | Spec for the showcase dashboard app |

AVRLM results produced so far: `results/a0/gating_v1.json`, `results/a1/energy_v1.json` (repo root).
ESC-50 audio is not included (licence CC BY-NC, ~600 MB): `git clone https://github.com/karolpiczak/ESC-50`.
