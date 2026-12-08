# Neuromorphic Conservation Patrol — Claude Code Build Pack

This pack turns the two research papers into working code. It is written for **Claude Code** to execute, phase by phase, with **you** carrying short status notes between Claude Code and the Claude chat where the papers are being written.

```
pack/
├── README.md                  ← you are here (read fully once)
├── COLLAB_PROTOCOL.md         ← how Claude Code, you and the paper chat work together
├── SESSION_PROMPTS.md         ← exact prompt to paste for each Claude Code session
├── avrlm/                     ← Paper A: drop into the AVRLM repo
│   ├── CLAUDE_APPEND.md       ← paste at the END of the repo's existing CLAUDE.md
│   ├── SPEC.md                ← phases A0–A9 with acceptance tests
│   └── PROGRESS.md            ← living log; Claude Code updates it every session
├── bass/                      ← Paper B: becomes a NEW repo "bass-sentinel"
│   ├── CLAUDE.md
│   ├── SPEC.md                ← phases B0–B7 (training → ESP32 firmware → power → field)
│   ├── BOM.md                 ← parts list with prices and wiring
│   ├── PROGRESS.md
│   └── research/              ← frozen reference: the exact code + results behind Paper B
│       ├── bass_lib.py                    (models, encoders, op counting, training)
│       ├── bass_experiments_cells.py      (every cell run, in order; cell 5 is a failed draft of cell 6)
│       ├── bass_experiments_notebook.ipynb
│       └── results/*.csv, bass_tradeoff.png
└── sentinel-command/          ← the showcase app (lives inside bass-sentinel/app)
    └── SPEC.md                ← phases S0–S6
```

## The system in one paragraph

**BASS nodes** (ESP32-S3 + microphone + accelerometer + LoRa) listen for chainsaws and other human-activity sounds with a spiking neural network that costs microjoules per decision, and watch their own health so a dead node is never mistaken for a quiet forest. Alerts travel as 4-byte LoRa packets to a gateway. **Sentinel Command** shows every node, alert and health state on a map, with an honest energy panel. When a threat is confirmed, a ranger presses **Dispatch UGV**, and the **AVRLM** robot view opens: a spiking LiDAR network maps the area at night, refining the map to 5 cm exactly where its own neurons say something interesting is happening ("neuromorphic foveation").

## Order of work (recommended)

| Week | Claude Code works on | Why first |
|---|---|---|
| 1 | AVRLM A0–A1 (honesty fixes, energy profiler v2) | Small, removes fatal flaws, teaches Claude Code the repo |
| 1–2 | BASS B0 (port research code, reproduce numbers) | Paper B results already exist; lock them in |
| 2 | BASS B0.5 (SNN architecture study on the 4070) | Biggest single upgrade to Paper B: close the SNN–CNN accuracy gap |
| 2–3 | AVRLM A2–A3 (SemanticKITTI + ANN twin) | Start long GPU downloads/training early |
| 2–3 | Order hardware (bass/BOM.md) | Shipping takes ~1 week |
| 3–4 | Sentinel Command S0–S3 in simulation mode | Demo-able early, no hardware needed |
| 4–6 | AVRLM A4–A6 (backbone, temporal encoding, foveation) | Core novelty of Paper A |
| 4–6 | BASS B1–B4 (real-time PC → ESP32 → LoRa) | Hardware arrives |
| 7 | BASS B5 (power measurement), S4–S5 (live data, UGV link) | Measured numbers for Paper B |
| 8 | AVRLM A7 (all experiments), BASS B6 (field test) | Final tables |
| 9 | S6 (judge demo script), A8–A9 polish | Showcase |

AICAS 2027 paper deadline is **13 April 2027** — this plan finishes with time for writing.

## How to start (first session)

1. Copy `avrlm/SPEC.md` and `avrlm/PROGRESS.md` into `AVRLM/docs/v2/`, and paste `avrlm/CLAUDE_APPEND.md` at the end of `AVRLM/CLAUDE.md`.
2. Open Claude Code in the AVRLM folder and say exactly:
   > Read CLAUDE.md, docs/v2/SPEC.md and docs/v2/PROGRESS.md. Follow COLLAB rules in CLAUDE.md. Start phase A0.
3. When the phase is done, Claude Code writes a **HANDOFF** block into PROGRESS.md. Paste that block into the paper chat. The chat reviews it, updates the paper, and tells you if anything must change before the next phase.

Read `COLLAB_PROTOCOL.md` before the first session.
