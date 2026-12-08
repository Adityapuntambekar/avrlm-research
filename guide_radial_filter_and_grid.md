# Guide: Radial Filter + Two-Level Grid

Step-by-step instructions for Claude Code. Read `CLAUDE.md` in this repo
first if you haven't — it has the interface contract and design decisions
this guide assumes as ground truth.

## Environment notes — read before running anything

- **The Python command on this machine is `py`.** Not `python`, not
  `python3`, not `py3`, not `python.exe`. Always use `py script.py`,
  `py -m pip install <package>`, `py -m pytest`, etc. Do not try other
  keywords "to see what works" — `py` is confirmed correct. If `py` itself
  fails, stop and report the exact error rather than guessing at
  alternatives.
- **You are pre-approved to install libraries.** Run
  `py -m pip install numpy numba scipy` (and anything else genuinely
  required for this task) without asking for confirmation first. Only pause
  and ask if something needs a nonstandard source or an unusually large
  dependency.

## Scope for this task

Build exactly two things:
1. The radial filter
2. The two-level (50cm / 5cm) hierarchical grid structure

Do **not** implement elevation/height aggregation, class-ID aggregation, or
event-driven update logic in this task — those are separate follow-up
guides. Stop once the two items above are built and verified; don't keep
going into later scope on your own initiative.

## Success criteria (goal-driven — loop on these, don't just eyeball code)

```
1. Environment ready        -> verify: py -c "import numpy, numba, scipy; print('ok')" prints ok
2. radial_filter.py built   -> verify: test script asserts hold on build_scene() and the boundary ring
3. grid.py built             -> verify: sub-cell containment check passes exactly (not approximately) on the boundary ring
4. Full pipeline sanity      -> verify: build_scene() runs end-to-end through both, printed summary is sane
```

---

## Step 1 — Confirm environment

- `py --version`
- `py -m pip list` — check what's already installed
- Install anything missing: `py -m pip install numpy numba scipy`
- Verify: `py -c "import numpy, numba, scipy; print('ok')"` prints `ok`.

## Step 2 — Read the existing context

- Read `CLAUDE.md` in full (interface contract, fixed design decisions).
- Read `synthetic_lidar_data.py` in full — this is your only test data
  source for this task. Do not write your own separate test data generator.

## Step 3 — Create `radial_filter.py`

Implement a single function:

```python
def radial_filter(points: np.ndarray):
    """
    points: (N, 4) float32, ego-centric meters (X, Y, Z, Intensity).
    Returns boolean masks (not copies), so labels/spikes can be indexed
    the same way by the caller.

    inner_mask: r <= 10.0
    outer_mask: 10.0 < r <= 100.0
    Points with r > 100.0 satisfy neither mask and are effectively dropped.
    """
```

- Compute `r = sqrt(x**2 + y**2)` vectorized — no Python `for` loop over
  points.
- Boundary convention: inner zone includes exactly `r == 10.0`, outer zone
  starts just above it. This must match Step 4's parent-cell rule — don't
  pick a different convention there.

**Verify** (write this as a short script, `test_radial_filter.py`, not a
manual read-through):
- Run `synthetic_lidar_data.build_scene()` through it. Assert
  `inner_mask.sum() + outer_mask.sum() <= N`, and assert no point with
  `r > 100.0` is `True` in either mask.
- Run `synthetic_lidar_data.generate_boundary_stress_ring()` through it and
  print how many points land in each mask — don't assume they all land in
  one zone, some will jitter past 10.0m by design.
- Print the counts. Re-run this script after any later change that touches
  `radial_filter.py`.

## Step 4 — Create `grid.py`: the two-level grid

Use the exact formulas already agreed below — do not derive or substitute
your own approach.

Constants:
```python
INNER_RES = 0.05   # 5cm
OUTER_RES = 0.50   # 50cm
INNER_RADIUS = 10.0
OUTER_RADIUS = 100.0
```

Parent (50cm) cell index — one shared origin at the UGV `(0,0)`, grid spans
`-100m` to `+100m`:
```python
parent_ix = floor((x + OUTER_RADIUS) / OUTER_RES)
parent_iy = floor((y + OUTER_RADIUS) / OUTER_RES)
```

Subdivision decision, made **per parent cell** (using the cell's center, so
a single cell is never half-subdivided):
```python
parent_center_x = (parent_ix + 0.5) * OUTER_RES - OUTER_RADIUS
parent_center_y = (parent_iy + 0.5) * OUTER_RES - OUTER_RADIUS
subdivide = sqrt(parent_center_x**2 + parent_center_y**2) <= INNER_RADIUS
```

Sub-cell (5cm) index — only for points in a subdivided parent cell,
computed as a **local offset from that specific parent cell's own corner**,
never from an independently-derived origin:
```python
parent_origin_x = parent_ix * OUTER_RES - OUTER_RADIUS
parent_origin_y = parent_iy * OUTER_RES - OUTER_RADIUS
local_x = x - parent_origin_x   # always in [0, OUTER_RES)
local_y = y - parent_origin_y
sub_ix = floor(local_x / INNER_RES)   # 0..9
sub_iy = floor(local_y / INNER_RES)
```

Wrap this in a small class (e.g. `VariableResolutionGrid`) with a method
like `assign_cells(points)` returning, per point, its resolution tier and
cell index. Keep it minimal — no persistence or event-driven state yet,
that's later scope.

**Verify** — this is the important check, don't rush it:
- Run `generate_boundary_stress_ring()` through the grid. For every
  subdivided point, confirm its sub-cell bounds fall entirely inside its
  parent cell's bounds (`parent_origin <= sub_cell_min` and
  `sub_cell_max <= parent_origin + OUTER_RES`, both x and y). This must
  hold exactly, within ~1e-6 floating point tolerance — not "close enough."
- Confirm `OUTER_RES / INNER_RES == 10` is computed in code, not hardcoded
  as a separate magic number anywhere else.
- Run `build_scene()` through the full radial_filter -> grid pipeline and
  print: total points assigned, inner vs outer point counts, number of
  unique parent cells touched, number of unique sub-cells touched.

## Step 5 — Stop and report

Once Steps 1-4 pass their verify checks, stop. Summarize what you built,
what you verified (with actual output, not just "tests passed"), and any
assumption you made that wasn't explicitly covered above — per CLAUDE.md's
"Think Before Coding," surface it in your report rather than silently
burying it in the code.
