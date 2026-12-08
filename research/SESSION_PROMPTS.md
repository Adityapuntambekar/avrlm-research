# Copy-paste prompts for Claude Code sessions

Open a **fresh** Claude Code session for each line. Paste the prompt exactly. When it finishes, copy the HANDOFF block from PROGRESS.md into the paper chat.

## AVRLM repo (Paper A)

| Session | Prompt |
|---|---|
| A0 | `Read CLAUDE.md (especially the v2 section), docs/v2/SPEC.md phase A0, and the last two entries of docs/v2/PROGRESS.md. Write your plan into PROGRESS.md, then do phase A0. Finish with a HANDOFF block.` |
| A1 | `Session start ritual from CLAUDE.md. Do phase A1 (energy profiler v2). Write the toy-network test first, with the hand arithmetic in its docstring, then the implementation. HANDOFF at the end.` |
| A2 | `Session start ritual. Do phase A2. Before writing loaders, tell me exactly which files to download for SemanticKITTI and RELLIS-3D, and where to put them; wait for me to confirm they are in place.` |
| A3 | `Session start ritual. Do phase A3. Launch the 3-seed runs through scripts/launch.py and end the session once they are running; record the run ids in PROGRESS.md.` |
| A3b | `Session start ritual. The A3 runs listed in PROGRESS.md should be finished. Read their results.json files, fill the A3 HANDOFF with mean±std, and stop.` |
| A4 | `Session start ritual. Do phase A4 in two steps: (1) the set-abstraction layers plus the overfit test; HANDOFF; (2) in a new session, full training runs.` |
| A5 | `Session start ritual. Do phase A5. Write the moving-box unit test first.` |
| A6 | `Session start ritual. Do phase A6. Build the dense ground-truth map before writing any policy, and test the budget invariant.` |
| A7 | `Session start ritual. Do phase A7: make_tables.py and make_figures.py must regenerate everything from results/ with no typed numbers.` |
| A9 | `Session start ritual. Do phase A9. Start with the patrol API (A9.5) and its test, then the foveation and energy views.` |

## bass-sentinel repo (Paper B + app)

| Session | Prompt |
|---|---|
| B0 | `Read CLAUDE.md, docs/SPEC.md phase B0, docs/PROGRESS.md. Port research/bass_lib.py into bass_snn/ without changing maths, then reproduce research/results/bass_summary.csv within ±0.02 AUROC/AP. HANDOFF.` |
| B1 | `Session start ritual. Do phase B1 (real-time PC detector, streaming one frame at a time).` |
| B2 | `Session start ritual. Do phase B2. The bit-exact C test is the acceptance gate.` |
| B3 | `Session start ritual. Do phase B3 step by step. After each hardware step, give me exact wiring/flashing instructions and wait for my readings before continuing.` |
| B5 | `Session start ritual. Do phase B5. Give me a measurement checklist; I will run it and paste readings; you record them verbatim and build power.json and the battery-life plot.` |
| S0–S3 | `Read CLAUDE.md and app/SPEC.md. Do phase S<n>. Every simulated value shows a SIMULATED chip. Use research/results/*.csv for detection and energy numbers in the simulator.` |

## When to come back to the paper chat

- After every phase HANDOFF (paste it).
- When a result contradicts the spec's expectation (paste HANDOFF + the results JSON).
- Before changing anything in `research/` (it is the frozen reference for Paper B).
