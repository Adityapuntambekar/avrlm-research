# Sentinel Command — Build Spec (showcase app for both papers)

Lives in `bass-sentinel/app/`. Purpose: make judges *see* the system working — honest, live, beautiful — in simulation today and with real nodes later.

**Stack:** FastAPI + SQLite (SQLModel) + WebSocket backend; React + Vite + TypeScript + Tailwind frontend; MapLibre GL (offline-capable vector tiles or a simple satellite raster) for the map; Recharts for charts; Framer Motion for alert animations. Runs with one command: `docker compose up` **or** `make dev` (uvicorn + vite).

**Golden rule:** every simulated quantity carries a visible `SIMULATED` chip; real data shows `LIVE`. Judges trust honest demos more.

## Data model
- `Node(id, name, lat, lon, mode: LIVE|SIM, battery_pct, tier: FULL|DEGRADED|DTN, health_bits, last_seen)`
- `Alert(id, node_id, ts, threat: chainsaw|saw|engine|footsteps|unknown, confidence, status: NEW|ACK|DISPATCHED|RESOLVED, spike_raster_ref?)`
- `Heartbeat(node_id, ts, health_bits, tier, battery, rssi, snr)`
- `EnergySample(node_id, ts, source: OPS_MODEL|MEASURED, uJ_per_decision, avg_uW)`
- `Patrol(id, alert_id, started, status, avrlm_session)`

Packet decoder shared with firmware: `app/backend/packets.py` implements the exact 4-byte layouts in `docs/SPEC.md` B3.6, with round-trip tests.

## S0 — Skeleton (1 session)
Backend + frontend scaffolding, health endpoint, WebSocket `/ws` broadcasting events, SQLite migrations, CI test run. Dark tactical theme (match AVRLM's "Nocturne"/radar look: near-black background, amber alerts, teal healthy, red compromised; one mono font for data).

## S1 — Simulation engine (1–2 sessions)
`backend/sim.py`, seeded and reproducible:
- N nodes (default 12) on a forest map region (e.g., a stylised block of a tiger reserve — fictional coordinates are fine; label it "illustrative").
- Ambient events per node as a Poisson process; threats injected by scenario scripts; detection probability vs distance & SNR taken from **Paper B results files** (`research/results/bass_noise_summary.csv`), false alarms from measured FA/hour — so the sim is grounded in the paper's numbers, not invented.
- Energy per decision from `bass_cv_summary.csv` (ops model) and, once B5 exists, `power.json` (measured). Battery drains accordingly; SMFC trickle modelled as a SIMULATED band.
- RF tier failover: per-link success probability; DTN buffer drained when a "Bio-Mule" (ranger icon) walks within range.
- Watchdog faults injectable: dead mic, clipping, flooded (Lungfish), cable cut, encoder saturation.

## S2 — Main screens (2 sessions)
1. **Command Map** — nodes as pulsing dots coloured by health; alert ripples animate from the node; LoRa links drawn as faint arcs to the gateway; DTN-buffered alerts shown as hollow dots until a mule collects them. Side drawer: alert queue with ACK / DISPATCH buttons.
2. **Node Detail** — the detection's **spike raster** (layer 1/2 spikes over the 5 s window, from the SNN), readout probability trace, watchdog checklist with each bit green/amber/red and *why*, battery forecast (days remaining at current event rate).
3. **Energy Lab** — per-decision energy bars: SNN-direct / SNN-rate / SNN-delta / CNN / DSP (from Paper B results), with and without wake-gating; slider "events per day" → projected battery life per chemistry (2×AA, 18650, D-cell LiSOCl₂), with the SMFC band. Toggle OPS_MODEL vs MEASURED.
4. **Health Board** — fleet table: tier, last heartbeat, faults; a "silent node" detector (no heartbeat for 2× interval) that marks a node UNKNOWN — the paper's "silent failure" point made visible.

## S3 — Judge demo mode (1 session) — scripted, 3 minutes, reproducible
`scenarios/night_patrol.yaml`, played with a big "▶ Run demo" button and a narration panel:
1. 00:00 Night, rain noise rising; all nodes healthy, fleet energy ticking at µW.
2. 00:20 Node 7 hears a chainsaw (alert, confidence, spike raster pops up).
3. 00:40 Node 3 floods → Lungfish check → radio off, HIBERNATE (amber), not a false "all clear".
4. 01:00 Node 5's cable is cut → emergency packet → COMPROMISED (red).
5. 01:20 Node 9 alert can't reach gateway → stored (DTN) → ranger "Bio-Mule" walks past → delivered late with original timestamp.
6. 01:40 Operator presses **Dispatch UGV** on node 7's alert → AVRLM patrol view opens (S5).
7. 02:30 UGV map shows a person-sized dynamic object near node 7; alert RESOLVED.
Every step labelled LIVE or SIMULATED.

## S4 — Live hardware bridge (after B4)
`backend/serial_bridge.py` (USB serial JSON from gateway) and `backend/mqtt_bridge.py`. Live nodes and sim nodes coexist on the map. Latency measurement: gateway receive ts vs node ts.

## S5 — AVRLM patrol integration (after AVRLM A9.5)
- Connect to `ws://localhost:8765/patrol` (AVRLM patrol server). `POST /dispatch` with the alert location.
- Patrol view: top-down foveated map tiles (5 cm tiles glow where AVRLM refined), dynamic objects with trails, UGV pose, and AVRLM's energy panel side by side with the BASS node's energy — "the whole patrol, end to end, in microjoules and millijoules".
- If AVRLM server is offline, show a recorded replay (`REPLAY` chip).

## S6 — Polish & packaging
- Screen recording script for the paper's supplementary video; screenshots for both papers' "system" figures.
- `README` with 3 commands; Docker image; seed data; offline mode (no internet at the venue).
- Accessibility: colour + icon for every state (not colour alone).

Acceptance (each phase): Playwright smoke test opens the app, runs the demo scenario headless, and asserts the 7 scenario states appear in order; backend pytest for packets, sim determinism, and the energy/battery maths.
