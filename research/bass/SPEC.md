# BASS — Build Spec (Paper B)

**Paper:** *BASS: An Always-On Spiking Acoustic Sentinel for Anti-Poaching with Self-Diagnosing Edge Nodes*

Claims the build must support (or refute — report honestly):
- **C1** A 13.6k-parameter spiking detector matches a compact CNN/DSP baseline on chainsaw and human-intrusion sound detection (ESC-50, 5-fold CV) — *results already produced in the paper chat; see research/results*.
- **C2** Encoder choice (direct / rate / send-on-delta) trades accuracy against operation count; the paper reports where each wins.
- **C3** The on-device watchdog detects injected sensor/encoder/network faults with a low false-fault rate on healthy audio.
- **C4** On a real ESP32-S3 node, measured energy per decision and average power (INA219) support multi-month battery life with a cascaded wake pipeline; SMFC harvesting is modelled, not claimed.
- **C5** End-to-end: a sound played in the field reaches Sentinel Command as an alert over LoRa, with measured latency and detection range.

---

## B0 — Port & reproduce (1 session)
1. Copy `research/bass_lib.py`, `research/bass_experiments_cells.py` and `research/results/*` from the build pack.
2. Refactor into `bass_snn/` (features.py, encoders.py, models.py, ops.py, train.py, watchdog.py) **without changing maths**. Keep `research/` untouched as the frozen reference.
3. `scripts/reproduce.py --task T1_chainsaw --folds 1-5`: download ESC-50 (`git clone https://github.com/karolpiczak/ESC-50`), run the full CV, write `results/b0/*.csv`.
4. Uses GPU if present (the laptop's RTX 4070), but results must match CPU within tolerance.

Acceptance: per-model mean AUROC and AP within ±0.02 of `research/results/bass_summary.csv` (seeds fixed; GPU nondeterminism allowed within tolerance). Report any larger gap as a finding, don't tune it away.

## B0.5 — SNN architecture study on the GPU (1–2 sessions) — HIGH PRIORITY for paper strength
The paper chat's results show the feed-forward SNN trailing the CNN badly on precision (T2 AP 0.31 direct / 0.27 delta vs CNN 0.58). Closing part of that gap is the single biggest upgrade to Paper B. Try, with **model selection on validation folds only** (never test folds):
1. Recurrent LIF layer 1 (`snn.RLeaky`, all-to-all), learnable β per neuron.
2. Spiking 1D convolution over frequency (kernel 5, 16–32 channels) before the FC layers, i.e. a spiking time–frequency front end comparable to the CNN's receptive field.
3. Delta encoder with an added slow "level" channel (rate-coded band energy at 1/4 frame rate), so steady sounds like chainsaws are not invisible to it.
4. Longer training (80–120 epochs), threshold and surrogate slope sweep.
Keep the same splits, metrics and op counting (`ops.py` must count conv and recurrent synapses correctly — add tests). Report every variant tried, not only the best, in `results/b05/variants.csv`.
Acceptance: table of variants with val AP (selection) and test AP/energy (reporting); HANDOFF names the chosen variant and its gap to the CNN.

## B1 — Real-time PC detector (1 session)
- `realtime/run.py`: `sounddevice` mic stream at 16 kHz → 50 ms hop log-mel (same filterbank) → encoder → SNN stepped **one frame at a time** (streaming state, no 5 s buffering) → alert when readout probability > threshold for ≥ K consecutive frames (K configurable, default 6 = 300 ms).
- Watchdog running alongside (see B3 list) printing health state.
- Terminal UI (`rich`) showing live spike raster, readout, health. Publishes alerts to the Sentinel Command API (`POST /api/alerts`) when `--app` is given.
Acceptance: playing ESC-50 chainsaw test clips from a laptop speaker triggers alerts; a 10-minute recording of room/outdoor ambience produces ≤ the false-alarm rate measured in research (report actual count).

## B2 — Quantise & export (1 session)
- Post-training int8 weights (per-layer scale), int16 membrane, fixed-point decay (beta=0.9 ≈ 230/256), integer threshold.
- `export/to_c.py` writes `firmware/node/include/snn_weights.h` + `snn_config.h`.
- `export/ref_fixed.py`: Python fixed-point reference identical to the C code.
Acceptance: (a) fixed-point Python vs float PyTorch: AUROC drop ≤ 0.01 on the CV test folds; (b) C code compiled on PC (`gcc`) vs fixed-point Python: **bit-exact** spike rasters on 100 clips (`tests/test_c_bitexact.py`).

## B3 — ESP32-S3 node firmware (2–3 sessions, hardware needed)
PlatformIO project, ESP-IDF framework (preferred for power control) or Arduino core.
1. **Audio:** INMP441 over I2S @16 kHz; DMA ring buffer.
2. **Features on device:** 1024-pt FFT via `esp-dsp`, same 40-band mel filterbank (generated table), log via lookup.
3. **Encoder + SNN** from `snn_weights.h`, stepped every 50 ms hop.
4. **Cascaded wake pipeline:**
   - Stage 0 (always on): ADXL362 in wake-up mode (motion threshold, interrupt pin) — and a cheap analog/RMS sound-level check on a low-rate ADC or the mic in a low-duty mode.
   - Stage 1: on wake, run the SNN for N seconds; go back to light/deep sleep if no detection.
   - Measure and log: time awake, frames processed, spikes per layer.
5. **Watchdog (C3)** — every check produces a status bit; heartbeat every H minutes:
   - Front-end: clipping fraction > p_clip; RMS variance < v_min over 60 s (dead/blocked mic).
   - Encoder: spike density outside [lo, hi] learned from training-set percentiles (1st–99th).
   - SNN: hidden-layer firing rate outside training percentiles; membrane stuck (variance ≈ 0).
   - Physical: "Lungfish" pads = two copper pads to a GPIO/ADC (wet → hibernate radio); umbilical continuity = a loop wire through the probe cable to a GPIO with pull-up (cut → emergency packet).
   - Network tier: FULL / DEGRADED / DTN (store-and-forward) as 2 bits.
6. **LoRa (SX1262 via RadioLib):**
   - Alert payload (4 bytes): `node_id:8 | threat:3 | conf:5 | minute_of_day:11 | seq:5`.
   - Heartbeat (4 bytes): `node_id:8 | health_bits:12 | tier:2 | battery:6 | seq:4`.
   - Retry → secondary channel/SF → store in RTC/flash ring buffer + BLE advertisement (DTN "Bio-Mule" mode; a phone app or the gateway's BLE scanner collects it).
Acceptance: bench demo — chainsaw clip from speaker → alert received at gateway; pulling the mic data line → "dead mic" health bit within 60 s; shorting Lungfish pads → radio off + hibernate; cutting the loop wire → emergency packet.

## B4 — Gateway (1 session)
ESP32 + SX1262 (or a Heltec/LilyGO LoRa board) → decodes packets → USB serial JSON lines **and** optional Wi-Fi MQTT (`bass/alerts`, `bass/heartbeat`). Adds RSSI/SNR. Satellite backhaul is SIMULATED in the app (no hardware), clearly labelled.
Acceptance: `app` receives live packets via `serial_bridge.py`.

## B5 — Power measurement (1–2 sessions, user measures)
- INA219 (or better: a Nordic PPK2 if the user can get one — ~₹9–10k; far more accurate at µA) in series with the node's supply. Logger script `power/log_ina219.py` on a second microcontroller or the PC.
- Measure: deep-sleep current, wake-check current, SNN inference energy per frame (toggle a GPIO around inference; integrate current × voltage), LoRa TX energy per packet (per SF), BLE advert energy.
- `power/budget.py` fills the paper's P_BASS equation with **measured** terms and plots battery-life vs event rate (events/day) for 2×AA lithium, 18650, and LiSOCl₂ D-cell. SMFC: overlay the 1–100 µW band from literature as SIMULATED harvest.
Acceptance: `results/b5/power.json` with each measured term ± spread over ≥ 5 repetitions; the plot regenerates from it.

## B6 — Field test (1–2 days outdoors + 1 session analysis)
Protocol (`field/PROTOCOL.md`):
- Location: a park/farm edge/campus garden (no real chainsaw needed): play ESC-50 *test-fold* chainsaw/hand-saw/engine clips and a few licensed recordings from a calibrated Bluetooth speaker at 1 m reference level (measure dB with a phone SPL app, report it) at distances 5, 10, 20, 40, 60 m; 20 plays per distance; node at 2 m height on a tree.
- Overnight ambient run (≥ 8 h) with no plays → false alarms per hour (the number rangers care about).
- Record node logs + gateway logs; latency = gateway receive time − play time (sync clocks via NTP/phone).
Acceptance: `results/b6/field.json` with detection rate vs distance, FA/hour, latency median/95th.

## B7 — Paper hand-off
`scripts/make_tables.py`, `scripts/make_figures.py` regenerate all Paper B tables/figures from `research/results` + `results/b*`. Paste the HANDOFF into the paper chat.
