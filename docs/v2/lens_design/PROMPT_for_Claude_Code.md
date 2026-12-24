# Prompt for Claude Code: build AVRLM Lens, the Paper A demo app

Paste everything below the line into Claude Code, opened in the AVRLM repo on branch `v2-research`.

---

## Task

Build **AVRLM Lens**, an interactive web app that lets a reviewer *see* Paper A's result on **real SemanticPOSS data**. The robot keeps a coarse 50 cm 2.5D map everywhere, and "looks closer" at 5 cm only where the network sees something worth it. Every number on screen must come from our results files or from data you export with code in this repo. Nothing can be typed in by hand.

A design mockup already exists, and its screenshots and source are in **`docs/v2/lens_design/`**. Open `README.md` there first, then look at every screenshot before you write any UI code.

- Match the mockup's look and behaviour, but drive it with real data.
- Take exact colours, camera maths, animation timings and spike colours from `Lens3D.dc.html` / `Main.dc.html`, as the README points out.
- Those two files use claude.ai's design runtime and won't run on their own: read them as reference, don't ship them.
- The mockup's scene, motion and spike counts are illustrative. Its panel numbers come from our results files.
- `docs/v2/lens_design/` is committed design documentation. `.gitignore` ignores `*.md`, so add its README with `git add -f`.

## Read first (one phase per session, as CLAUDE.md says)

1. `docs/v2/lens_design/README.md` and its five screenshots (the design to match).
2. `CLAUDE.md`, `docs/v2/SPEC.md` (find the phase for the demo app; if none exists, stop and ask me which phase number to use), and the last two entries of `docs/v2/PROGRESS.md`.
3. `avrlm/mapping/foveation.py` and `scripts/a6_foveation.py`: the app must reuse these functions, not re-implement them.
4. `results/a6/foveation.json`, `results/a4/seeds_T1.json`, `results/a4/table_v2.json`, plus whatever the spike_density A/B/C runs have produced by now.

Write a short plan into PROGRESS.md "In progress" before coding. Commit after each green test. Run `pytest -q` before every commit. Push only to remote `mine`, never to `origin`.

## Hard rules

- **Data licence:** SemanticPOSS is CC BY-NC-SA 3.0. Exported scan data goes in `apps/lens/public/data/`, which must be **git-ignored**. Never commit it, `data/` or `runs/`. Ask me before hosting the app anywhere public. The app's About panel credits SemanticPOSS and states the licence.
- **No AIT SLAMLab data in the app.** The SLAMLab trajectories (`~/Downloads/04_results`) stay out until Clemens gives permission. Use SemanticPOSS's own poses. The app may *quote* our published comparison ("poses checked against AIT SLAMLab: ATE 0.19–0.26 m") from `results/a2/slamlab_vs_dataset.json`, with the citation.
- **Honesty (enforced in review):**
  - Anything simulated carries a visible `SIMULATED` label.
  - The old 3-layer model is called `PointwiseSNN`, never PointNet++.
  - Energy numbers come only from `avrlm/energy.py`, shown with their accounting (32-bit/8-bit, SynOps, MACs, memory term).
  - The title language follows the pre-registered rule. Until the spike_density result passes it, the app says "network-guided", not "spike-driven".
  - Gated updates are **not** shown as a result until that experiment is measured.
- **Coordinate frame and handedness:** ego-centric per scan, metres, z up. The mockup's first 3D camera drew a mirror image, so add a test that proves the renderer is **not mirrored** (see Acceptance).
- Don't touch the v1 grid engine, the Streamlit dashboard or other members' modules.
- Hardware: RTX 4050 Laptop, 6 GB. Keep any inference batch within that.

## Part 1: data export (Python, `scripts/lens_export.py`)

Export test sequence **02** with the same sampling as A6 (`FRAME_STEP 5`, 100 scans, seed as in `a6_foveation.py prepare`) to compact binary files plus one JSON manifest:

- **Per scan:** points xyz (float32, ego frame), ground-truth label, predicted label (KD SNN model, `runs/eval_kd.npz`), per-point confidence (max softmax), and the dataset pose (4×4) so the replay can place scans in a common frame.
- **Spike counts per point:** the real counts from the final SNN, summed over timesteps, at the layer the A/B/C test chose on **validation**. If that choice isn't made yet, export both candidates (last SA, last FP), flag `"spike_layer": "pending"` in the manifest, and the app shows the Spikes mode with a `PENDING` label.
- **Moving-object instances:** for people and riders, per-scan instance id and centroid, using our whole-track motion rule (>2 m over the track, plus the windowed >0.3 m rule). These drive the time trails.
- **Map layers per scan, from `foveation.py`:** coarse 50 cm cells (max height, height variance, majority class), near-zone parent mask (centre ≤ 10 m), and for each policy (semantic, uncertainty, nearest, random, oracle, plus spike_density once it exists) and each budget in `BUDGETS`: the refined parent keys from `choose(...)` and the 5 cm sub-cell stats.
- **Metrics:** copy, don't recompute, the headline numbers from the results JSONs into the manifest, each with its source file path.

Write `tests/v2/test_lens_export.py`:
- The schema and counts match.
- Recomputing "fine cells stored, % of refine-all" and moving-object height MAE from the exported arrays reproduces `results/a6/foveation.json` (kd model, semantic policy, budgets 0.1 and 0.2) within 1e-6.
- Exported refined keys equal what `choose()` returns.

## Part 2: the app (`apps/lens/`, Vite + TypeScript + three.js)

Static, no backend, loads the exported files. Two screens with a nav (**Map** / **3D scan**).

### Look (from the mockup)
- **Map screen**, light "survey sheet" theme: background #E9EEF2, ink #14233A, grid #9FB0C2/#C5D0DB, sage #6E9C7F, slate #4C6A8A, magenta #B0127A, amber #E08A00.
- **3D screen**, dark theme: background #04070B.
  - Height ramp #3B4CC0 → #2FB8E8 → #4CD97B → #F2E14A → #F0703C.
  - People magenta #FF4FB8 with a radial glow.
  - Refined cells amber #FFB347, path yellow #FFD23F, robot as a white wireframe.
- Font: Archivo, with tabular numerals. Sentence case. No all-caps labels except the `SIMULATED` / `PENDING` badges.

### Map screen
- Top-down 50 cm grid of the current scan, with refined cells outlined in amber over a light majority-class fill.
- **Policy buttons:** Moving + unsure (semantic), Unsure only, Nearest first, Random, Spike density (disabled with "running" until the result exists).
- **Budget stops:** 0 / 10 / 20 / 50 / 100 %.
- Live metrics for the chosen policy and budget, read from the manifest: fine cells stored, % of the detail gain recovered, moving-object height MAE, label accuracy unchanged.
- **Energy panel** with a 32-bit / 8-bit toggle: SNN vs 2-bit ANN vs normal network, with mIoU ± std over 3 seeds.
- A scan slider.

### 3D scan screen: **Show: Still scan / Replay**
- **Still scan:** one real scan around the robot, with LiDAR rings visible, the dashed 10 m near-zone ring, amber wireframe boxes on refined parents, and glowing people.
- **Replay** (plays on load, stops under `prefers-reduced-motion`):
  - The robot drives sequence 02 using the dataset poses, with the driven path bright and the rest faint.
  - A rotating beam lights points as it passes. In real data, colour by the point's azimuth relative to the sweep.
  - **The 2.5D map builds up as blocks:** each 50 cm cell rises to its max height the first time it is seen. Use an `InstancedMesh` of boxes.
  - **5 cm cells follow the action:** refined parents (chosen policy + budget) rise as amber boxes with their 10×10 sub-grid on top, and fade out when no longer chosen.
  - **Controls:** play/pause, 0.5× / 1× / 2×, a scrub slider, and "Scan n of 100".
  - A live line: "Near the robot now: k of N near-zone cells refined (x %)".
- **Colour modes, both views:** Height, Class (predicted), Confidence (dark blue = sure → cyan = unsure), **Spikes** (0 dark → blue → violet → white for 1–3+, real counts from Part 1).
- **Time trails** (toggle): for each moving person, their points from the last 2.5 s, lifted 0.9 m per second back in time, with a spine line through the centroids. This is the event-camera space-time look.
- **Camera presets:** Orbit (drag; optional auto-turn), Chase (behind the robot along its heading, 7 m look-ahead), Top-down (street left to right). Ease between presets; dragging switches to Orbit.
- **Top-down mini-map**, lower right: the whole route, revealed cells, robot, 10 m ring, people, refined cells.

### New features from the web research (build after the above works)
1. **Range-image strip:** the current scan unrolled as a 360° panorama under the 3D view (rows = beam elevation, columns = azimuth, colour = range or the current colour mode), with a playhead synced to the sweep. Waymo stores LiDAR scans as range images in this layout: https://waymo.com/open/data/perception/
2. **Eye-Dome Lighting** for the point cloud: a screen-space post-pass that darkens pixels where depth changes sharply, so walls, trees and cars read clearly without normals. Do it as a three.js post-process with a toggle. Background: https://www.esri.com/arcgis-blog/products/arcgis-pro/3d-gis/eye-dome-lighting/ and Potree (https://github.com/potree/potree).
3. **Terrain surface layer:** a shaded height surface from the 50 cm cells, with the 5 cm patches inset and visibly sharper. This is the ETH elevation-mapping style (grid_map renders height maps as 3D surfaces in RViz): https://github.com/leggedrobotics/grid_map
4. **Split-screen compare:** the same replay side by side, "Refine all" vs the chosen policy (or "Random" vs "Moving + unsure"), with synced cameras and live counters for fine cells stored and moving-object height error, all from Part 1's exported metrics.
5. **Export clip:** record 10 s of the canvas to WebM (`canvas.captureStream()` + `MediaRecorder`) for slides and talks. Burn the `SIMULATED` / `PENDING` badges into the video whenever they are visible on screen.
6. **About panel:** what the app shows, data source and licence (SemanticPOSS, CC BY-NC-SA 3.0), the AIT acknowledgement wording Clemens approved, and the paper title per the pre-registered rule.

Other references we drew from:
- Rerun's KISS-ICP example (timeline replay of a LiDAR pipeline): https://rerun.io/examples
- Ouster's viewer (distance rings, accumulated map mode, colour palettes): https://docs.ouster.com/sdk-docs/python/viz/index.html
- Event-based space-time point clouds (x, y, t): https://arxiv.org/abs/1903.06923

### Performance and accessibility
- Points via `BufferGeometry` + `ShaderMaterial` (size attenuation, per-point colour by mode on the GPU). One draw call per layer.
- Target 60 fps at 1440×900 on the RTX 4050 laptop and at least 30 fps on its integrated GPU. Show an FPS readout in a debug mode only.
- Keyboard:
  - Space toggles play/pause.
  - ← → step one scan.
  - Every button is reachable with Tab and shows a visible focus ring.
- Respect `prefers-reduced-motion`: no auto-play, no auto-turn, no beam animation.
- The canvas has a text label describing what it shows.

## Acceptance (all must pass; never weaken a test, ask instead)

1. `pytest -q`: all existing tests pass, plus `test_lens_export.py`.
2. `npm run build` succeeds, and `npm run test` (Vitest) covers:
   - the policy/budget → metric lookup against the manifest;
   - **handedness:** with the Top-down preset and heading +x, a point at (0, +5, 0) in the ego frame renders *above* the robot on screen, and a point at (+5, 0, 0) renders to its *right*. In Chase, a point on the robot's left renders left of centre.
3. A Playwright script saves screenshots matching the mockup views in `docs/v2/lens_design/` (same camera, colour mode and panel state), of: Still/Height, Replay/Chase/Spikes, Replay/Top-down/Confidence, the Map screen at budget 20 %, and the split-screen compare. Attach them to the PROGRESS entry.
4. Every number visible in the app traces to a manifest field that names its source file. Add `scripts/lens_audit.py`, which lists each on-screen number with its source, and paste its output into PROGRESS.
5. `git status` shows no data, checkpoints or exported scans staged.

## Report back

- What you built and the commit hashes.
- Screenshots.
- Measured FPS on the dGPU and the iGPU.
- Anything you labelled `SIMULATED` or `PENDING`, and why.
- Any place the real data looked different from the mockup's assumptions, for example if people trails are too short, or if the refined cells don't follow movers as cleanly as expected. Report it honestly, with the numbers.

Then write the HANDOFF block, commit, and push to `mine`.
