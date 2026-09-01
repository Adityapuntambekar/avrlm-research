# Implementation Plan — Next Tasks (Grid Engine)

Continuation of `guide_radial_filter_and_grid.md`. Read `CLAUDE.md` first if
starting fresh. Current status: `radial_filter.py` and `grid.py` are built
and verified (see `project_summary.md` for full results), with one known
issue to fix before building on top of them.

Same environment rules apply throughout: use `py` only (never `python` /
`python3`), and installing required libraries (`numpy`, `numba`, `scipy`) is
pre-approved without asking first.

Do each task in order. Don't start a task until the previous one's verify
step passes.

---

## Task 0 — Reconcile resolution authority (do this first)

**Problem:** `radial_filter.py` decides inner/outer per-point (`r <= 10`);
`grid.py` decides fine/coarse per-parent-cell-center. These disagree near
the boundary by design, but nothing currently says which one is the *actual*
source of truth once a point's data needs to go somewhere.

**Fix:**
- `grid.py`'s per-parent-cell-center rule becomes the sole authority for
  which resolution a point's data is stored at. This is the one that
  guarantees no half-subdivided cells.
- `radial_filter.py` is scoped down to a cheap pre-filter: only drop points
  with `r > 100.0` before they ever reach `grid.py`. Its inner/outer split
  can stay in the file as a diagnostic/reporting utility, but must be
  documented as non-authoritative — add a one-line docstring note saying so.
- Decide and document explicitly: does `grid.assign_cells()` call the
  out-of-range drop internally, or does it require pre-filtered input from
  the caller? Pick one, state which and why.

**Verify:**
- Existing `test_radial_filter.py` and `test_grid.py` still pass unchanged.
- New test case: feed `grid.assign_cells()` a deliberately out-of-range
  point (e.g. `r = 150`). Confirm it's excluded or safely handled — not
  silently given a nonsensical index. This path was previously untested
  (`build_scene()` has zero out-of-range points).

---

## Task 1 — Per-cell elevation + class aggregation

**Goal:** for every occupied cell (fine or coarse), compute:
- `elevation_max` (max Z)
- `elevation_var` (height variance)
- `class_id` (majority vote among the cell's points)
- `point_count`

**Constraints (from CLAUDE.md):** vectorized only — NumPy grouping or
Numba, never a Python loop over points. Reuse the same
`np.unique(..., return_inverse=True)` grouping pattern already used in
`grid.py` for the subdivision decision, so the two modules stay consistent
in how they build a "cell key."

**Decide and document:** the concrete per-cell output structure (e.g. a
small array of records, or parallel arrays keyed by cell key). Whatever you
pick, it needs to carry: cell coordinates, resolution tier, and the four
fields above — this is what Task 3's handoff function will return.

**Verify:**
- `generate_pole()` scene: the cell(s) containing the pole should show
  `elevation_max` close to the pole height and `class_id == 1`.
- `generate_ground_plane()` scene: elevation near 0, low variance,
  `class_id == 0`.
- Print a handful of occupied cells for a manual sanity read, plus explicit
  assertions for the pole and ground cases above — don't rely on eyeballing
  alone.

---

## Task 2 — Event-driven persistent update logic

**Goal:** wrap the grid in a persistent object that keeps last-known
per-cell state across frames. On each new frame, only recompute cells that
contain at least one point with `spikes > 0` this frame (remember: spikes
are **counts**, check the sum, not equality). Every other cell keeps its
previous value untouched.

**Genuine design choice — state it, don't silently pick:** state storage
could be a dict keyed by cell key (sparse, matches the observed low active
cell count) or a dense preallocated array indexed by parent/sub indices
(simpler code, fine at this scale too). Pick one, and say why in your
report — both are defensible, per CLAUDE.md's "if multiple interpretations
exist, present them."

**Verify:** use `synthetic_lidar_data.build_moving_sequence()`.
- Run frame 0, capture the full cell state.
- Run frames 1-9. For cells *not* under the moving cluster's current
  position, assert their stored value is bit-for-bit identical to frame 0
  (proves they weren't recomputed).
- For cells currently under the moving cluster, assert they *do* update.
- Print, per frame, how many cells changed. For a correctly working
  event-driven system this should be a small number (roughly the cells the
  cluster currently occupies), not the whole grid — if it's close to the
  whole grid, something is re-triggering updates it shouldn't.

---

## Task 3 — Handoff function + memory metrics

**Goal:** build the actual function teammates integrate against:

```python
def generate_2_5d_grid(points, labels, spikes):
    """Returns the structured 2.5D grid (see Task 1's per-cell schema)."""
```

Wraps Tasks 0–2 into one call. Also add a small memory-metrics helper for
Member 5: active cell count, estimated bytes used by your sparse
representation, and a comparison number against what a naive dense 3D
voxel grid at 5cm resolution over the same area would cost — this is the
actual "why variable resolution" number for their benchmarking story.

**Before finalizing the output schema:** this is the one thing Member 4's
dashboard code will depend on directly. Lock the field names/shape and
flag it to the team once decided, so their dashboard code isn't built
against a schema that later changes underneath them.

**Verify:** call `generate_2_5d_grid()` on `build_scene()` and on one frame
of `build_moving_sequence()`. Print the returned schema/shape and the
memory metrics numbers.

---

## Task 4 — Integration validation

**Goal:** run the complete pipeline across all 10 frames of
`build_moving_sequence()` and confirm it holds together end to end.

**Verify:** a script that, per frame, prints: wall-clock time taken and
number of cells touched. Flag if per-frame timing looks like it wouldn't
sustain real-time frame rates once real point counts are known — this is a
sanity check, not a full benchmark (that's Member 5's job).

---

## Task 5 — Optional / stretch (only if time remains, only if asked)

- A literal recursive `QuadNode` class (true 4-way subdivision) as a
  judge-facing bonus artifact — not the runtime path, build only on request.
- Numba JIT tuning / profiling pass if Task 4's timing numbers show the
  vectorized NumPy approach isn't fast enough at real data volumes.
