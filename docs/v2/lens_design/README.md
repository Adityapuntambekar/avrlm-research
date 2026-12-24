# AVRLM Lens: design reference (mockup, 23 Dec 2026)

This is the agreed design for the Lens app, built as an interactive mockup in claude.ai.
The app you build must match its look and behaviour, but run on **real SemanticPOSS data**.
The mockup's scene, motion and spike counts are **illustrative**. Only the headline numbers
in its panels (18 %, 86 %, 0.39×, 0.640, the policy/budget table) come from results files.

## Screenshots

| File | What it shows |
|---|---|
| `01_map_screen.png` | Map screen, light survey-sheet theme: 50 cm grid, 10 m ring, amber refined cells, policy buttons, budget stops, metrics, energy panel with 32/8-bit toggle, scan slider. |
| `02_3d_replay_orbit_height.png` | 3D screen, full layout: header + Map/3D nav, control panel (Show, Camera, Colour, toggles, live line, 4 measured numbers), legend, mini-map, replay bar with SIMULATED badge. Orbit camera, Height colours, time trails on. |
| `03_3d_replay_chase_spikes_canvas.png` | Canvas only: Chase camera, Spikes colour mode (0 dark, then blue, violet, white), people with trails, amber 5 cm boxes with 10×10 sub-grid. |
| `04_3d_replay_topdown_confidence_canvas.png` | Canvas only: Top-down camera (street left to right), Confidence colours (dark blue = sure, cyan = unsure). |
| `05_3d_still_height_canvas.png` | Canvas only: Still scan view, the single-scan look with LiDAR rings, dashed 10 m ring, amber boxes, glowing people. |

## Source files (read as reference, do not ship)

`Main.dc.html` and `Lens3D.dc.html` are the mockup's code. They use claude.ai's design
runtime (the `<x-dc>` template, `{{bindings}}`, `DCLogic`), so they do **not** run on
their own. Read them for exact values and logic:

- **Colours, fonts, spacing:** inline styles in both files.
- **Camera (correct, not mirrored):** `makeProj()` and `camera()` in `Lens3D.dc.html`. This is a look-at camera with z up. Orbit / Chase (behind the robot, 7 m look-ahead, pitch 0.3) / Top-down (pitch 1.45), eased with k = 0.09 per frame. The earlier version was mirrored; do not copy any older code.
- **Map blocks:** one box per 50 cm cell, rising over 5 scans the first time the cell is seen. Sides at alpha 0.3, top at 0.75, edges at 0.35.
- **5 cm cells:** an amber box per refined parent, growing over 4 scans and fading over 8. Top face carries a 10×10 grid at 5 cm.
- **Time trails:** ages 0.1 to 2.5 s in 0.1 s steps, lift 0.9 m per second of age, alpha 0.5·(1 − age/2.7), every 5th point, plus a spine line through the centroids.
- **Spike colours:** `['#1A2836', '#3D7BFF', '#B06BFF', '#FFF4E0']` for 0, 1, 2, 3+ spikes. In the mockup the counts are *simulated* from confidence (`spikeN`). In the app they must be the network's real counts.
- **Beam sweep:** a 0.35 rad wedge, with points brightened by exp(−1.3·Δangle) behind the beam.
- **Mini-map:** bottom right, 300×124 px.

Live mockup (owner's claude.ai account only): https://claude.ai/artifact/EzYqwWApBf4ZGfmokG69iA
