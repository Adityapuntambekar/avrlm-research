# bass-sentinel — CLAUDE.md

Code base for Paper B: **"BASS: An Always-On Spiking Acoustic Sentinel for Anti-Poaching, with Self-Diagnosing Edge Nodes"**, plus the Sentinel Command showcase app.

## Layout (target)
```
research/        # exact experiment code that produced the paper's numbers (do not change results logic without a SPEC patch)
bass_snn/        # B0 python package: features, encoders, models, ops counting, watchdog
realtime/        # B1 PC real-time detector (mic -> alert)
export/          # B2 quantisation + C-header export + bit-exact tests
firmware/node/   # B3 ESP32-S3 node (PlatformIO, ESP-IDF or Arduino core)
firmware/gateway/# B4 LoRa gateway (ESP32 + SX1262 -> USB serial/MQTT)
power/           # B5 INA219 logging scripts + analysis
field/           # B6 field-test protocol, logs, analysis
app/             # Sentinel Command (see app/SPEC.md)
docs/SPEC.md, docs/PROGRESS.md, docs/BOM.md
```

## Collaboration rules (must follow)
1. One phase per session. Start: read this file, the current phase in `docs/SPEC.md`, the last 2 entries of `docs/PROGRESS.md`.
2. Read narrowly; never print audio arrays, datasets or long logs into context. Use a subagent for wide searches.
3. Write a 5–10 line plan into PROGRESS.md "In progress" before coding; commit after each green test (`B<phase>.<task>: ...`).
4. Done = all acceptance checks pass. Never weaken a test; ask instead.
5. Every number in PROGRESS.md cites the results file it came from. Never invent results, power figures or detection ranges.
6. Long runs log to `runs/<id>/` and write `results.json` at the end.
7. If the session gets long: stop cleanly, write HANDOFF, commit, ask the user to start a fresh session.
8. Hardware steps (flashing, wiring, measuring) need the user: give exact steps, wait for their reported readings, record them verbatim in PROGRESS.md with date.

## Honesty rules for the paper
- Anything simulated (SMFC power, sap-antenna RF, satellite link, multi-node swarms) is labelled SIMULATED in code, logs and UI.
- Energy: report ops-based estimates (from `bass_snn/ops.py`) and measured INA219 numbers separately; never mix them in one number.
- The canonical results are in `research/results/` (produced by the paper chat). B0 must reproduce them within tolerance before anything else changes.
