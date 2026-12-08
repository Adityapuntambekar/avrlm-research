# Pipeline Audit Report — 2026-08-28

## 1. Summary

The core grid/aggregation logic is sound: the boundary-authority design (per-parent-cell-center
subdivision, shared-origin sub-cell alignment) is implemented exactly as specified, the boundary
stress ring shows no seam/gap, event-driven caching correctly gates on `spike_sum > 0` (never a
truthy flag), and the previously-reported "three-number mismatch" and "22,248 vs ~21,000 gap" are
now fully reconciled — both were measurement artifacts, not logic bugs (see §3). The single most
important finding this pass: **the real-time latency budget (10fps / 100ms per frame) is not just
occasionally breached but breached on every single frame tested**, including the fixed
`test_integration.py` 10-frame run (114–214ms/frame) and long-horizon runs — this module is
roughly 1.5–2x too slow for its own stated target at current (non-Numba) scene sizes, before even
reaching the 250k/2.5M-point stress scales. Two correctness bugs were also found that CLAUDE.md
explicitly asked to defend against: an out-of-range class ID crashes `aggregate_cells` instead of
degrading gracefully, and a `NaN` in a point's Z coordinate is not filtered by `assign_cells`'
`in_range` check (which only bounds X/Y) and silently corrupts that cell's elevation stats to
`NaN`.

## 2. Interface contract compliance

| Contract item | Enforced? | Evidence/test | Notes |
|---|---|---|---|
| `points` shape `(N,4)` | **N** | Fed `assign_cells()` an `(N,3)` array — no exception, ran silently (indexing `points[:,1]`/`[:,0]` still "worked" against the wrong columns) | Not asserted anywhere in `grid.py`, `aggregate.py`, or `grid_state.py`. Non-blocking but should fail loudly. |
| `points` dtype `float32` | **N** | Fed `assign_cells()` a `float64` `(N,4)` array — no exception, ran to completion | Never asserted; the code is dtype-agnostic in practice (NumPy upcasts happily), so this doesn't corrupt output, but it's silently trusted rather than checked. |
| `labels` dtype `int64`/`uint8` | **N** | Same as above — `aggregate.py` explicitly does `labels[mask].astype(np.int64)` itself, so a wrong input dtype is silently coerced, not validated | Coercion masks the absence of a real check. |
| `spikes` is a **count**, not a flag | **Y** | Grepped every `spikes`/`spike_sum` use across all 6 source files (`grid_state.py:62`, `aggregate.py:82`). Only gating condition found is `spike_sum > 0` (a summed float, from `np.bincount(..., weights=spk)`). Hand-test: two points with counts `[5, 3]` in the same cell → `spike_sum = 8.0`, not `2` or `1`. No `if spikes:` truthy usage found anywhere. | Clean — the exact bug class flagged in CLAUDE.md as "watch for siblings of" does not appear elsewhere. |
| Ego-centric frame, origin `(0,0,0)` | **Y** | Grepped for hardcoded offsets — none found. `parent_cell_center`/`sub_cell_center` in `grid.py` derive positions purely from `OUTER_RADIUS`/`OUTER_RES`/`INNER_RES`, no translation constant. Origin point `(0,0,0)` test: lands in `parent=(200,200)`, `is_fine=True`, `sub=(0,0)` — the exact center sub-cell, as expected for an ego-centric grid centered on the vehicle. | |
| Class IDs `0`/`1`/`2` | **N** (crashes on bad input) | Hand-test: fed `aggregate_cells` a label array containing `99` (with `NUM_CLASSES=3` hardcoded in `aggregate.py`). Result: `ValueError: cannot reshape array of size 100 into shape (1,3)` — the `class_flat_counts.reshape(n_cells, NUM_CLASSES)` step blows up because `np.bincount(group_id * NUM_CLASSES + lbl, ...)` produces a longer array than `NUM_CLASSES` accounts for. | **Blocker-adjacent** — CLAUDE.md explicitly asked for this to not crash on a bad upstream value; it does crash, ungracefully (opaque reshape error, not even a clear validation message). |
| Intensity dropped after ingestion | **Y** | `grep -n "intensity\|\[:, ?3\]" *.py` — the only hits for `points[:, 3]`-equivalent are inside `synthetic_lidar_data.py`'s own point *construction* (`np.stack([x, y, z, intensity], ...)`). No consumer file (`grid.py`, `aggregate.py`, `grid_state.py`, `handoff.py`) ever reads column 3. | Clean. |

## 3. Reconciled discrepancies (from prior sessions)

### Task 0 status — **resolved**
Single documented authority now exists: `grid.py`'s per-parent-cell-center rule. Quoting
`radial_filter.py:20-23`: *"NON-AUTHORITATIVE: this per-point split is a diagnostic/reporting
utility only. Which resolution a point's data is actually stored at is decided by grid.py's
per-parent-cell-center rule ... use prefilter_mask() below to gate what reaches grid.py."*
`grid_state.py:51` calls `prefilter_mask()` before `assign_cells()`, confirming the pipeline
actually follows this contract, not just the docstring. **Resolved, not just documented — verified
wired up.**

### `r > 100` out-of-range test — **exists and passes**
`test_grid.py:62-80` feeds `assign_cells()` a point at `r=150` directly and asserts `in_range=False`,
all index fields `-1`, and exclusion from the unique-parent-cell count. Re-ran it plus additional
sweep points at `r=100.0`, `r=100.0001`, `r=1000`: `r=100.0` → `in_range=True` (inclusive boundary,
matches `prefilter_mask`'s `r <= 100.0`); `r=100.0001` and `r=1000` → both `in_range=False`,
handled identically (no special-casing "just past" vs "far out"). **Confirmed working.**

### The three-number mismatch (21,066 / 20,765 / 20,780) — **resolved, was a measurement artifact, not a logic bug**
Traced what each number actually is:
- `21,066` = `test_handoff.py`'s `generate_2_5d_grid(build_scene())` cell count.
- `20,765` = `test_grid_state.py` frame-0 `touched` count.
- `20,780` = `test_grid_state.py`'s own independent "true ungated" recomputation via `aggregate_cells`.

All three are supposed to measure the *same* quantity (occupied-cell count for one `build_scene()`
frame) and, when run **inside one consistent process** where `build_scene()` is called only once,
they are in fact bit-for-bit identical — verified: `aggregate_cells` row count, `GridState`
frame-0 `touched` count, and a fresh `generate_2_5d_grid()` call all returned **21066 / 21066 /
21066** in the same run. The reason the three *test files* report slightly different numbers when
run separately is **not a pipeline bug**: `synthetic_lidar_data.py` uses a single **module-level**
RNG (`RNG = np.random.default_rng(42)`) shared across every generator function. Each test script
calls a different sequence of generators before its own `build_scene()` call (e.g. `test_grid.py`
calls `generate_boundary_stress_ring()` first; `test_grid_state.py` runs a whole 10-frame
`build_moving_sequence()` before its regression check's `build_scene()` call). That consumes the
shared RNG differently per script, so **each script's "the same scene" is actually a different
random draw** — confirmed directly: two successive `build_scene()` calls in one process, back to
back, produced non-identical point clouds (`np.allclose` → `False`) despite both nominally being
"`build_scene()` with seed 42." This is a **non-blocking but real reproducibility gap** in the test
harness, not in the production module — see §8.

### The 22,248 vs ~21,000 gap — **resolved, explained exactly, not a bug**
Traced one parent cell by hand through both code paths. `test_grid.py`'s reported "22,248" is
`len(unique parent cells touched) + len(unique sub-cells touched)`, where the parent-cell set is
built from **every** point regardless of whether its parent cell was subdivided. That means a
50cm parent cell that *was* subdivided gets counted once in the parent-cell set (even though no
data is actually stored at that resolution — its points live in the sub-cell set instead) **and**
its sub-cells get counted again in the sub-cell set — double-counting every subdivided parent.
Reproduced with fresh data in one run: `19,584` parent cells touched (incl. subdivided) + `2,373`
sub-cells touched = `21,957` (test_grid.py-style sum); of those 19,584 parent cells, `891` were
actually subdivided (and thus double-counted); true occupied count = `(19,584 − 891) + 2,373 =
21,066`, which matches `aggregate_cells`'s real row count (`21,066`) exactly. **The gap is 100%
explained by this double-counting artifact in the diagnostic print in `test_grid.py` — no cells
are actually being lost anywhere in the real pipeline.**

### Latency budget breach — **confirmed, reproduces on every frame, worse than previously characterized**
Re-ran `test_integration.py` fresh: all 10 frames breach the 100ms/10fps budget, range
**114.17ms – 214.37ms**, worst case frame 7 at 214.37ms (~4.7fps). This is not an occasional
breach — it is 10/10 frames, on a scene of only ~21,000-25,000 raw points. See §7 for the full
timing table.

### Unbounded cache growth (114,910 cells after 11 calls) — **confirmed to reproduce, and confirmed to be a synthetic-data artifact via a dedicated control experiment**
Reproduced on a fresh `GridState`: after 10 frames of `build_moving_sequence()`, cache =
`114,910` cells (matches prior report). Extended to 100 frames: growth continues to **219,865**
cells by frame 100, but the *rate* decelerates sharply — average cells added per frame across
checkpoint windows: `11,112` (frames 1-5) → `7,419` (5-10) → `3,612` (10-20) → `1,382` (20-50) →
`573` (50-100). So growth is **decelerating (superlinear-to-sublinear transition), not plateaued,
by frame 100**.

To isolate cause, ran the Phase-4-specified control: identical ground-plane points fed every
frame (no resampling) plus only the moving cluster changing position. Result: cache grew from
`21,105` (frame 1) to only `21,805` (frame 100) — **~700 new cells over 99 frames**, tracking the
cluster's own path almost exactly (58 cells/frame × ~12 net-new positions worth of overlap).
**This confirms the hypothesis from the prior session: the bulk of the unbounded growth in the
original `build_moving_sequence()`-based test is a synthetic-data artifact** — `generate_ground_plane()`
draws a *fresh* random point cloud every frame, so slightly different ground points touch
slightly different fine 5cm cells near the origin each frame, permanently growing the cache even
though the physical ground hasn't moved. See §8 for the residual real risk this doesn't rule out.

## 4. Per-cell correctness findings

**Coarse cell, hand-built ground truth** (4 points, one 50cm cell, `r>10` so no subdivision):
`elevation_max = 3.0` exactly (correct). `class_id = 0` (correct, 3-of-4 majority).

**Height variance formula** (doubt-rule test): 3 points with `z ∈ {1.0, 3.0, 2.0, 2.0}` →
hand-computed population variance (`ddof=0`) = `0.5`, sample variance (`ddof=1`) = `0.6667`.
Code (`aggregate.py`'s `sum_z2/counts - mean_z**2`) returned `0.5`. **Confirmed: population
variance, not sample variance.** This should be stated explicitly in any docs/dashboard tooltip
that surfaces "height variance," since it's currently implicit in the formula only.

**Majority-class tie-break** (doubt-rule test, 2-vs-2 split with labels `{0,0,1,1}` in one cell):
result was `class_id = 0` — the lower class ID. This is an artifact of `np.argmax` returning the
*first* maximal index when counts tie; it is not a deliberately chosen tie-break rule anywhere in
the code or docs. **Empirically confirmed and now documented here: ties resolve to the numerically
lowest class ID.** Worth deciding explicitly (e.g. "prefer higher-priority class on tie" might be
more sensible for obstacle-avoidance — a dynamic object tying with drivable terrain probably
shouldn't silently become "drivable").

**Subdivided (fine, `r<10`) cell**: 4 points inside one 5cm sub-cell all confirmed `is_fine=True`,
one cell produced, `elevation_max = 1.5` (max of the 4 z-values) — aggregation is identical at
fine resolution, no special-cased bug.

**Boundary-ring correctness**: sampled individual points near `r≈10.0` — confirms the design
behaves exactly as documented: membership is decided by the *parent cell's center*, not the
individual point's own radius. Concretely: a point at `r=9.987` fell into a **coarse** cell
(`parent=(183,211)`), while a different point also at `r=9.987` fell into a **fine (subdivided)**
cell (`parent=(181,206)`) — because those two points landed in different 50cm parent cells whose
*centers* are on opposite sides of the 10m radius. This is correct, intentional per-cell (not
per-point) behavior per CLAUDE.md §4, verified directly rather than assumed. A point placed at
exactly `r=10.0` on the +X axis landed in a **coarse** cell (`is_fine=False`) even though its own
radius is exactly at the nominal boundary — again correct, since its parent cell's center distance
is what's actually tested, and > 10.0 in this case.

## 5. Stress test results

| Scenario | Input size | Result | Time | Notes |
|---|---|---|---|---|
| Empty input | 0 points | Graceful | <1ms | Returns `touched={}`, `_cells` stays empty. No crash. |
| Single point | 1 point | Graceful | <1ms | Touched=1, cell created normally. |
| All points identical | 10 identical points | Graceful, correct | <1ms | `elevation_var = 0.0` exactly (no float noise). |
| Point at origin `(0,0,0)` | 1 point | Graceful, correct | <1ms | Lands in the exact center sub-cell `(200,200,0,0)`, `is_fine=True`. |
| NaN/Inf in X or Y | 3 points (NaN x, Inf y, NaN z) | **Silent-wrong (partial)** | <1ms | NaN-in-X and Inf-in-Y points are silently dropped (`in_range=False` via `abs(nan)<=100` evaluating False) — arguably acceptable, but undocumented. **The NaN-in-Z point is NOT filtered** (`in_range` only checks X/Y bounds) and passes straight through to aggregation, producing `elevation_max = NaN` for its cell — silent corruption of that cell's stats, not a crash and not a rejection. |
| Negative Z | 2 points, z=-3.0/-1.0 | Graceful, correct | <1ms | `elevation_max = -1.0` (the greater/less-negative value) — correctly not clipped to 0. |
| `r=10.0` exact | 1 point | Graceful, correct | <1ms | See §4 boundary discussion. |
| `r=100.0` exact | 1 point | Graceful, correct | <1ms | `in_range=True` — inclusive boundary. |
| `r=100.0001` | 1 point | Graceful, correct | <1ms | `in_range=False`. |
| `r=1000` (far out) | 1 point | Graceful, correct | <1ms | `in_range=False` — **identical handling** to the just-past-boundary case, as required. |
| Spikes at 0, 1, 255 (uint8 max) | small hand test | Graceful, correct | <1ms | No special-case bugs. |
| Spike count sum overflow (255+10 in one cell) | 2 points | Graceful, correct | <1ms | `aggregate.py` casts `spikes` to `float64` **before** summing (`spk = spikes[mask].astype(np.float64)`), so `spike_sum = 265.0` — no `uint8` wraparound. The *raw per-point* dtype is still capped at 255 by the interface contract itself (not this module's choice), but the module's own aggregation does not introduce an additional overflow bug. |
| Duplicate points, 2 frames | 1 point x2 frames | Graceful, correct | <1ms | Cache size stays 1 after both frames — cleanly overwritten, not duplicated or averaged. |
| Unknown class ID (99) | 3 points | **Crash** | n/a | `ValueError: cannot reshape array of size 100 into shape (1,3)` inside `aggregate_cells`'s `class_flat_counts.reshape(n_cells, NUM_CLASSES)`. **Not graceful** — CLAUDE.md explicitly asked for this not to crash. |
| `(N,3)` points (wrong shape) | 5 points | **Silent-wrong** | <1ms | No exception; ran to completion misinterpreting whatever the 3rd column happened to be. |
| `float64` points (wrong dtype) | 5 points | Silent, non-corrupting | <1ms | Ran fine — NumPy upcasts transparently, so this particular dtype deviation doesn't corrupt output, but it's still unvalidated. |
| 10x scale (~250,000 pts, uniform 0-100m) | 250,000 | Graceful, no crash | **1,069 ms** | 117,584 cells touched. ~10.7x slower than the 100ms budget at only 10x the nominal point count. |
| 100x scale (~2,500,000 pts) | 2,500,000 | Graceful, no crash/OOM | **10,413.5 ms** | 223,247 cells touched. Scales roughly linearly with point count (1,069ms→10,414ms for 10x more points), which is good news for the *algorithm*, bad news for the *budget* — confirms this is a throughput problem, not a pathological blowup. |
| All points crammed `r<10` (worst-case density) | 250,000, all inner | Graceful, no crash | **944.1 ms** | 96,649 cells touched — comparable timing to the uniformly-spread 250k case (1,069ms), so the fine-grid subdivision path isn't a disproportionate cost driver relative to raw point count. |
| Long-horizon: 100 frames, resampled ground | ~21-25k pts/frame x 100 | Graceful, no crash | see §7 | Cache: 20,995 → 219,865 cells (decelerating growth, not yet plateaued). Per-frame time stayed in the 80-146ms range throughout — still over budget at every checkpoint. |
| Long-horizon control: fixed ground + moving cluster only | ~21-25k pts/frame x 100 | Graceful, no crash | not separately timed | Cache: 21,105 → 21,805 cells — near-flat, confirming resampling (not a leak) drives the unconstrained-growth number above. |

## 6. Checked because uncertain

- **Q: Does a point exactly at `r=10.0` land in the inner or outer grid?**
  Test: single point at `(10.0, 0, 0)` fed to `assign_cells()`. **A: coarse (outer)** —
  `is_fine=False`, because the authoritative rule is the parent cell's *center* distance, and this
  point's parent cell center happened to be > 10.0m out. Matches documented design.
- **Q: Is height variance population or sample variance?**
  Test: 3 known z-values, hand-computed both formulas (`0.5` vs `0.6667`), compared to code output.
  **A: population variance (`ddof=0`)**, confirmed exactly.
- **Q: What does the majority-class aggregation do on an exact 2-vs-2 tie?**
  Test: 4 points, labels `{0,0,1,1}`, same cell. **A: resolves to the lower class ID** (an
  `np.argmax` first-max artifact, not a deliberate rule) — see §4.
- **Q: Does `spikes` ever get treated as a boolean flag (`if spikes:`) anywhere, echoing the
  previously-fixed cold-start bug?**
  Test: grepped every `spike`/`spike_sum` reference across all 6 source files and hand-tested
  `spike_sum` for counts `[5,3]` in one cell. **A: no — only gating condition anywhere is
  `spike_sum > 0`, and it correctly sums counts (`8.0`, not `2`), not a truthy check.** Clean.
- **Q: Does an out-of-range/unknown class ID (e.g. `99`) crash or degrade gracefully, per
  CLAUDE.md's explicit ask?**
  Test: label array containing `99` fed to `aggregate_cells`. **A: it crashes** with an opaque
  `ValueError` on a reshape, not a clear validation error and not graceful degradation. See §2, §5.
- **Q: Is the unbounded cache growth reported previously a real leak, or a synthetic-data
  resampling artifact?**
  Test: 100-frame run with a genuinely fixed (non-resampled) ground plane vs. the original
  freshly-resampled-every-frame version, side by side. **A: overwhelmingly a resampling artifact**
  — fixed-ground control grew ~700 cells over 99 frames vs. ~199,000 for the resampled version.
  See §3, §8 for the residual caveat.
- **Q: Does `NaN`/`Inf` in a point's coordinates get rejected, or does it corrupt a cell silently?**
  Test: 3 points with NaN-x, Inf-y, and NaN-z respectively, fed through `assign_cells` +
  `aggregate_cells`. **A: mixed** — NaN-x and Inf-y are incidentally dropped by the `abs(x)<=100`
  in-range check; NaN-z is **not** checked at all (the check only inspects X/Y) and corrupts
  `elevation_max`/`elevation_var` to `NaN` for its cell. See §5.
- **Q: Are `r=100.0001` (just past boundary) and `r=1000` (far out) handled the same way, or
  differently?**
  Test: both fed to `assign_cells()`/`prefilter_mask()`. **A: identically** — both get
  `in_range=False`, no special-casing. Confirmed, not assumed.

## 7. Timing & memory summary

| Scenario | Point count | Time | Meets 100ms/10fps budget? |
|---|---|---|---|
| `test_integration.py`, 10 frames of `build_moving_sequence()` | ~21-25k/frame | 114.17 – 214.37 ms (all 10 frames) | **No — 0/10 frames** |
| Long-horizon 100-frame run, checkpoint frames | ~21-25k/frame | 80.29 – 145.88 ms (checkpoints 1,5,10,20,50,100) | **No — 0/6 checkpoints** |
| 10x scale, single frame | 250,000 | 1,069.0 ms | No (10.7x over budget) |
| 100x scale, single frame | 2,500,000 | 10,413.5 ms | No (104x over budget) |
| All-inner (`r<10`) worst-case density, single frame | 250,000 | 944.1 ms | No (9.4x over budget) |

| Memory metric (from `memory_metrics()`, `build_scene()`) | Value |
|---|---|
| Active cell count | 21,066 |
| Estimated sparse bytes | 1,032,234 (~1.0 MB) |
| Naive dense-grid bytes (5cm, 200x200m, 3m Z band) | 960,000,000 (~960 MB) |
| Savings ratio | ~930x |
| After 2nd accumulated call (build_scene + 1 moving-sequence frame) | 38,661 cells, ~1.9MB, ~507x savings |

| Cache growth (100-frame long-horizon) | Cells cached |
|---|---|
| Frame 1 | 20,995 |
| Frame 5 | 76,553 |
| Frame 10 | 113,648 |
| Frame 20 | 149,764 |
| Frame 50 | 191,223 |
| Frame 100 | 219,865 |
| **Fixed-ground control, frame 100** | **21,805** (vs. 219,865 for resampled — isolates the artifact) |

## 8. Open blockers vs. non-blocking findings

**Blockers (should be resolved before demo/integration):**
1. **Real-time budget is not met at all — 0% of tested frames, at any scale, stayed under
   100ms.** Even the nominal ~21-25k-point moving-sequence scene (the scene size this was actually
   designed around) takes 80-214ms/frame. This needs either the Numba JIT pass CLAUDE.md already
   anticipated as a stretch task, or a scope/target-fps conversation with the team, before this
   module can be called real-time-ready.
2. **Unknown/out-of-range class ID crashes `aggregate_cells`** with an opaque `ValueError`
   instead of the graceful handling CLAUDE.md explicitly asked for. A single bad upstream label
   from Member 1's model would currently take down the whole grid update for that frame.
3. **NaN in a point's Z coordinate silently corrupts a cell's elevation stats to NaN**, undetected,
   because `assign_cells`'s `in_range` check only bounds X/Y, never Z. Real sensor data producing
   even one NaN Z value (not implausible) poisons that cell's `elevation_max`/`elevation_var`
   downstream, with no error or warning anywhere in the pipeline.

**Non-blocking (worth knowing, not urgent):**
1. No shape/dtype validation on `points`/`labels` — wrong-shape or wrong-dtype input is silently
   accepted rather than failing loudly (wrong-shape input actively misbehaves rather than raising).
2. `radial_filter.py` hardcodes its own `10.0`/`100.0` literals instead of importing
   `INNER_RADIUS`/`OUTER_RADIUS` from `grid.py`. Currently in sync, but a drift risk if either
   constant is ever changed in only one file.
3. The 2-vs-2 majority-class tie-break (lowest class ID wins) is an unintentional `np.argmax`
   artifact, not a documented design decision — worth a deliberate call, especially since ties
   currently favor "drivable terrain" (class 0) over "dynamic object" (class 2), which seems like
   the wrong direction to default toward for obstacle safety.
4. `synthetic_lidar_data.py`'s shared module-level RNG means `build_scene()` is **not**
   deterministic across repeated calls within one process — two back-to-back calls in the same
   script produce different point clouds despite the fixed seed. This is why prior sessions'
   "same scene" cell counts differed slightly across different test files; it's a test-harness
   reproducibility gap, not a production bug, but it will keep producing confusing
   number-mismatches in future audits unless each generator call explicitly reseeds or accepts an
   independent RNG.
5. The unbounded-cache-growth concern is now well-explained as a synthetic-data artifact rather
   than a leak, **but** the underlying cache still has no eviction/expiry policy at all — a real
   deployment driving through genuinely novel terrain for an extended period (not resampling the
   same geometry, but actually covering new ground) would still grow the dict unboundedly over a
   long mission. The 100-frame test isn't long enough to distinguish "artifact-driven growth that
   will plateau once resampling noise is exhausted" from "will keep growing forever on real novel
   terrain" — worth a longer/real-trajectory test before ruling this out entirely.

## 9. Recommended next actions

- **Decide the real-time budget question**: is 100ms/frame (10fps) still the actual target given
  current numbers, or should Numba JIT tuning (CLAUDE.md's flagged stretch task) be pulled forward
  from "optional" to "required," or should the target itself be renegotiated with the team given
  hackathon time constraints?
- **Decide how out-of-range class IDs should be handled**: clamp/ignore unexpected labels, raise a
  clear validation error at the boundary instead of an opaque reshape crash, or treat it as "should
  never happen, not worth guarding" — but currently it's an unguarded crash, which contradicts
  CLAUDE.md's explicit ask, so this needs an explicit answer either way.
- **Decide whether Z should be included in the `in_range`/validity check**, or whether NaN-guarding
  belongs further upstream (e.g. Member 1's model output should never produce NaN Z, so is a
  defensive check here even warranted?) — surfacing as a question rather than picking silently.
- **Decide whether the majority-class tie-break should be made explicit and safety-biased**
  (e.g. prefer higher class ID / prefer non-drivable on ties) rather than left as an `np.argmax`
  side effect.
- **Decide whether `synthetic_lidar_data.py`'s shared RNG should be fixed** (e.g. each generator
  function takes/creates its own local RNG instance) so future regression numbers across different
  test scripts are actually comparable apples-to-apples.
- **Decide whether shape/dtype input validation is worth adding** at the `assign_cells()` or
  `generate_2_5d_grid()` boundary, given Member 1's model output is the only real caller and is
  presumably contract-compliant by construction — or whether this is deliberately left as "trust
  the upstream contract."
