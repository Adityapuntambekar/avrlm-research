# Full Pipeline Audit + Stress Test Guide — Variable Resolution 2.5D Grid Engine

**Hand this file to Claude Code as-is.** Goal: find every remaining
correctness discrepancy across the whole pipeline (`radial_filter.py` →
`grid.py` → `grid_state.py` → aggregation → `generate_2_5d_grid()`), then
stress-test it to find where it actually breaks. Write everything to
`AUDIT.md` at the end — this file is the process, `AUDIT.md` is the product.

## Ground rule — the doubt rule (applies to every phase below)

**If you're not sure whether something is correct, don't write it into the
report as a claim — write a small isolated test for exactly that thing
first, then report the test result.** This applies to single specific
behaviors, not general re-verification of everything. Examples of the
difference:

- ❌ Vague doubt, don't chase: "I'm not 100% sure the whole aggregation
  module is right" → not actionable, skip.
- ✅ Specific doubt, write a test: "I'm not sure whether a point exactly at
  `r=10.0` goes to the inner or outer grid" → write a 5-line test with one
  point at exactly `(10.0, 0, 0)`, run it, report the actual behavior.
- ✅ Specific doubt, write a test: "I'm not sure if `height variance` is
  population or sample variance" → construct 3 points with known variance
  by hand, feed them to one cell, compare against both formulas.

Every time this happens, log it in `AUDIT.md` under **"Checked because
uncertain"** (template in Phase 6) with the specific question, the test
written, and the actual answer — this is exactly the kind of check that
caught the spike-gating bug last time, so don't skip logging it even when
the answer turns out to be "fine."

---

## Phase 1 — Recon & interface-contract audit

**Step 1: Full file map + read everything once.**
```bash
find . -name "*.py" | sort
wc -l *.py
```
Read, in order: `CLAUDE.md`, `radial_filter.py`, `grid.py`, `grid_state.py`,
the aggregation module, `generate_2_5d_grid()`'s file, `synthetic_lidar_data.py`,
and every `test_*.py`.

**Step 2: Contract compliance audit.** For each item in the confirmed
interface contract (Section 3 of the original project summary), grep for
where it's enforced and confirm it's actually checked, not just assumed:

- [ ] `points` shape `(N,4)`, dtype `float32` — is this asserted anywhere,
  or silently trusted? Test: pass `(N,3)` or `float64` and see what happens
  (should fail loudly, not silently misbehave).
- [ ] `labels` dtype `int64`/`uint8` — same check.
- [ ] `spikes` is a **count**, not a boolean flag — grep every place spikes
  is consumed (`grep -n "spikes" *.py`) and confirm nothing does
  `if spikes:` (truthy-flag treatment) where it should do `if spikes > 0:`
  or actually use the count value (e.g. for weighting). A stray boolean
  treatment here is exactly the class of bug you just fixed — check for
  siblings of it.
- [ ] Ego-centric frame, UGV at `(0,0,0)` — confirm nothing hardcodes an
  offset or assumes a non-origin sensor position.
- [ ] Class IDs `0`/`1`/`2` — confirm aggregation's "majority class" logic
  handles a 4-way or unknown class ID without crashing (even though the
  contract says only 3 exist, defend against a bad upstream value).
- [ ] Intensity dropped after ingestion — confirm it's actually never
  referenced past the ingestion step (`grep -n "intensity\|\[:, 3\]" *.py`).

**Step 3: Confirm the SUBDIV_FACTOR and resolution boundary are actually
consistent everywhere**, not just in `grid.py`. Grep for `10.0`, `0.5`,
`0.05`, `100.0` across every file — flag any hardcoded literal that
duplicates a value already computed elsewhere (e.g. if `grid_state.py` or
the aggregation module has its own independent `10.0` boundary constant
instead of importing `grid.py`'s, that's a drift risk even if the values
currently agree).

---

## Phase 2 — Reconcile every open discrepancy from prior sessions

Don't re-derive these from scratch — go confirm or refute each specific
open item:

- [ ] **Task 0 status** (radial_filter's per-point `r<=10` rule vs. grid.py's
  per-parent-cell-center rule) — is there now a single documented
  authority? Quote the actual code/comment that establishes it. If still
  unresolved, this is a **blocker finding**, not a minor note — mark it as
  such in `AUDIT.md`.
- [ ] **`r > 100` out-of-range test** — does it exist now? Run it. Also
  write one yourself if it's missing, and report what actually happens to
  a point with `r=150` today (dropped cleanly? crashes? silently binned
  into the outer grid incorrectly?).
- [ ] **The three-number mismatch from the previous fix** — the report
  claimed 21,066 / 20,765 / 20,780 were "exact matches" for the same
  quantity but they differ by up to ~1.5%. Find out what each of those
  three numbers actually measures (grep the test files, don't guess) and
  write one sentence in `AUDIT.md` explaining why they differ, or confirm
  they should be identical and this is a live bug.
- [ ] **The 22,248 (grid-logic touch count) vs ~21,000 (post-fix pipeline
  occupied-cell count) gap (~5.5%)** — confirm whether this is expected
  (e.g. a parent cell that's subdivided being counted differently between
  "touched" and "occupied") or an unexplained loss. Trace one specific
  parent cell that has subdivisions through both code paths by hand if
  needed to settle this — don't leave it as a hand-wave.
- [ ] **Latency budget breach** (71–136ms/frame, some frames under 10fps)
  — confirm this reproduces on a fresh run, and get the actual worst-case
  frame time, not just the range that was reported.
- [ ] **Unbounded cache growth** (114,910 cells after 11 calls) — confirm
  this reproduces, and additionally run it out further (see Phase 4,
  long-horizon stress test) to see if it's linear, superlinear, or
  plateauing more slowly than 11 frames can show.

---

## Phase 3 — Per-cell correctness audit (values, not just counts)

Counts being right doesn't mean the *content* of each cell is right. This
was never checked in prior sessions — do it now with hand-computable
ground truth, not just the synthetic scene's random points.

**Step 4: Build a tiny synthetic input by hand (not from
`synthetic_lidar_data.py`) where you know the right answer in advance.**
Example construction:
```python
import numpy as np
# 4 points, all landing in the same known 50cm coarse cell, r > 10 so no subdivision
points = np.array([
    [15.0, 15.0, 1.0, 0.5],
    [15.1, 15.0, 3.0, 0.5],   # max height should be 3.0
    [15.0, 15.1, 2.0, 0.5],
    [15.1, 15.1, 2.0, 0.5],
], dtype=np.float32)
labels = np.array([0, 0, 1, 0], dtype=np.int64)  # majority class should be 0
spikes = np.array([1, 1, 1, 1], dtype=np.uint8)
```
Feed this through the real pipeline and assert:
- [ ] Max height == 3.0 exactly
- [ ] Height variance matches a hand-computed value (state which formula —
  population vs. sample variance — and confirm the code matches; this is a
  "doubt rule" candidate, test it explicitly)
- [ ] Majority class == 0 (3 of 4 points), and separately test a tie
  (2-vs-2 split) to see what the tie-break rule actually is — this is
  almost certainly undocumented, find out empirically and record it
- [ ] The 4 points land in exactly one cell, not split across cells

**Step 5: Do the same for a subdivided (inner, `r<10`) cell** — hand-build
4–6 points inside a single 5cm sub-cell, confirm elevation/class
aggregation works identically at the fine resolution, not just coarse.

**Step 6: Boundary-ring correctness** — take a handful of points from
`boundary_stress_ring()` (r ≈ 10.0 exactly) and manually verify, for a few
individual points, which resolution each one actually lands in and whether
that matches whatever Task 0's resolved authority rule says it should.

---

## Phase 4 — Stress test suite (find where it actually breaks)

Run each of these as isolated scripts. For each, record: did it crash, did
it silently produce a wrong-but-plausible result, or did it degrade
gracefully? All three are different findings — don't collapse "no crash"
into "passed."

**Adversarial inputs:**
- [ ] Empty input: `points = np.zeros((0,4), dtype=np.float32)` — should
  return an empty/valid grid, not crash.
- [ ] Single point.
- [ ] All points identical (same X,Y,Z) — does aggregation handle a
  variance calculation on a single distinct value correctly (var=0)?
- [ ] Point exactly at origin `(0,0,0)` — the UGV's own position.
- [ ] Points with `NaN` or `Inf` in X/Y/Z/Intensity — should this be
  rejected/filtered, or does it currently corrupt a cell silently? This is
  worth checking even though it's not in the interface contract, because
  real sensor data will produce NaNs eventually.
- [ ] Negative Z values (point below the UGV plane, e.g. a downward slope
  or pit) — confirm elevation aggregation handles negative max-height
  correctly, doesn't clip to zero.
- [ ] A point exactly at `r=10.0` (already covered in Phase 3, re-run here
  as part of the systematic sweep) and exactly at `r=100.0`.
- [ ] A point at `r=100.0001` (just past the boundary) and `r=1000` (far
  out of range) — confirm both are handled the same way, not differently.
- [ ] Extreme spike counts: `spikes` at `0`, `1`, `255` (uint8 max), and if
  spikes is meant to support higher counts, one that overflows the dtype —
  does this wrap silently or get caught?
- [ ] Duplicate points at the exact same coordinates across two different
  input frames — confirm `GridState.update()`'s cache correctly overwrites
  rather than duplicating or averaging unexpectedly.

**Scale stress test:**
- [ ] 10x the normal point count (~250,000 points) in one frame — record
  wall-clock time and confirm no crash/OOM.
- [ ] 100x (~2.5M points) if it survives 10x — same.
- [ ] All points crammed into `r < 10` (worst case for subdivision — every
  point forces fine-grid cells) — this is the actual worst-case density
  scenario, more informative than a uniformly spread scene. Record timing
  and cell count.

**Long-horizon stress test (for the unbounded-growth question from Phase 2):**
- [ ] Run 50, then 100 continuous frames of `build_moving_sequence()`-style
  input through the same running `GridState`. Plot/record cell count and
  per-frame latency at frames 1, 5, 10, 20, 50, 100. Does growth look
  linear, or is it slowing down? Does latency track cell count linearly,
  or worse?
- [ ] Separately, construct a synthetic "real sensor" scenario — a
  **fixed, non-resampled** ground plane (build it once, feed the identical
  points every frame) plus only the moving cluster changing — and run the
  same 50–100 frame test. This isolates whether the unbounded growth is a
  synthetic-data artifact (as hypothesized last session) or a real
  property of the system. Report both curves side by side.

---

## Phase 5 — Timing & memory summary

Consolidate every timing/memory number gathered above into one table in
`AUDIT.md` (see template) rather than leaving them scattered across phase
sections — the report needs one place a reader can check "does this meet
the real-time budget" at a glance.

---

## Phase 6 — Write `AUDIT.md`

Create `AUDIT.md` in the repo root with exactly this structure:

```markdown
# Pipeline Audit Report — [date]

## 1. Summary
3-5 sentences: overall verdict, and the single most important finding.

## 2. Interface contract compliance
Table: contract item | enforced? (Y/N) | evidence/test | notes

## 3. Reconciled discrepancies (from prior sessions)
One subsection per item from Phase 2, each with: the original claim,
what was actually found, and current status (resolved / still open /
was a false alarm).

## 4. Per-cell correctness findings
Results from Phase 3's hand-built ground-truth tests, including the
undocumented tie-break rule found for majority class.

## 5. Stress test results
Table: scenario | input size | result (crash/silent-wrong/graceful) |
time | notes. One row per Phase 4 item — don't summarize away failures.

## 6. Checked because uncertain
One entry per "doubt rule" test performed anywhere in this audit — question,
test written, actual answer. This section is expected to be non-empty;
an audit with nothing logged here probably means checks were skipped, not
that everything was already certain.

## 7. Timing & memory summary
Consolidated table from Phase 5.

## 8. Open blockers vs. non-blocking findings
Explicitly split findings into two lists — what must be fixed before the
demo/integration, and what's worth knowing but not urgent. Don't leave this
merged into one undifferentiated list.

## 9. Recommended next actions
Phrased as decisions for the human/team, not fixes already made — same
convention as the previous debugging session.
```

Do not fix any bugs found during this audit unless explicitly told to —
this pass is diagnostic only. Every finding goes into `AUDIT.md`, not into
a silent code change.
