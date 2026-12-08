# Debug Guide — Reconcile Cell-Count Discrepancy (Member 3 Grid Engine)

**Hand this file to Claude Code as-is.** It is read-first, then test-only —
no production files should be modified until Phase 4 explicitly says so.

---

## 0. The problem statement (read this before doing anything)

Two runs of the *same* `build_scene()` output (24,700 points) produced wildly
different cell counts:

| Source | Fine cells | Coarse cells | Total |
|---|---|---|---|
| `test_grid.py` (grid logic only) | 2,279 | 19,969 | **22,248** |
| Full pipeline via `generate_2_5d_grid()` | 127 | 433 | **560** |

That's a ~40x drop. The leading hypothesis: **event-driven gating
(`spikes > 0`) is being applied on the very first/cold-start frame**, so only
points that happen to spike get stored, instead of the frame establishing a
full baseline map. This guide verifies or kills that hypothesis, and checks
whether "Task 0" (radial_filter vs. grid.py boundary-authority reconciliation)
was actually completed before Tasks 1–3 were built on top of it.

Do not assume the hypothesis is correct — Phase 1 and Phase 2 exist to prove
or disprove it with evidence before anything gets changed.

---

## Phase 1 — File reconnaissance (read-only)

**Step 1: Map the repo.**
```bash
find . -name "*.py" -not -path "*/node_modules/*" | sort
cat CLAUDE.md 2>/dev/null | head -100
```

**Step 2: Open and read these files in full, in this order:**
1. `radial_filter.py`
2. `grid.py`
3. Whatever file defines `generate_2_5d_grid()` (the handoff function —
   grep for it if unsure: `grep -rn "def generate_2_5d_grid" .`)
4. The spike-count generator inside `synthetic_lidar_data.py`
   (`grep -n "spike" synthetic_lidar_data.py`)
5. `implementation_plan_next_tasks.md`
6. `test_grid.py` (specifically the assertions around
   `unique parent cells touched` / `unique sub-cells touched`)

**Step 3: While reading, answer these specific questions in a scratch note
(don't skip — this determines what Phase 3 needs to test):**

- [ ] Where exactly does event-driven gating happen — inside `grid.py`
  itself, or inside `generate_2_5d_grid()`, or both?
- [ ] What is the gating condition, verbatim (e.g. `if spike_count > 0:`)?
- [ ] Does `synthetic_lidar_data.py`'s spike generator return 0 for most
  points, or is spike count densely populated? (`grep -n "def.*spike"`
  then read the body — look for anything like `np.random.poisson` with a
  low rate, or a fixed fraction of points getting spikes=0.)
- [ ] Is there any explicit "cold start" / "first frame" branch anywhere
  that bypasses gating? If yes, is it actually being hit?
- [ ] **Task 0 check:** does any code currently declare which of
  `radial_filter.py`'s per-point `r<=10` rule or `grid.py`'s
  per-parent-cell-center rule is authoritative? Search for comments or
  flags referencing this (`grep -rn "authorit\|10m\|boundary" *.py`). If
  nothing reconciles it, Task 0 was **not** done — flag this explicitly in
  your final report, it's a prerequisite gap, not a nice-to-have.
- [ ] **Out-of-range check:** does any test feed `grid.py` a point with
  `r > 100`? (`grep -rn "r > 100\|out.of.range\|out_of_range" test_*.py`).
  If none exists, flag it — the summary says this was never tested.

---

## Phase 2 — Reproduce both baseline numbers exactly

Don't touch production files. Just re-run what already exists to confirm
the discrepancy is real and not a stale/misreported number.

**Step 4: Re-run the grid-only test and capture its printed counts.**
```bash
python test_grid.py 2>&1 | tee /tmp/test_grid_rerun.log
grep -i "unique.*cell" /tmp/test_grid_rerun.log
```
Confirm it still says ~19,969 parent / ~2,279 sub-cells for `build_scene()`.
If the number has drifted, note the new number and use it as ground truth
below instead of 22,248.

**Step 5: Run `generate_2_5d_grid()` on `build_scene()` ALONE — not the
10-frame moving sequence — so you're comparing apples to apples with Step 4.**
Write a throwaway script (do not add this to the repo yet):

```python
# /tmp/repro_baseline.py
from synthetic_lidar_data import build_scene
from grid_engine_module import generate_2_5d_grid  # adjust import to actual module name

points, labels, spikes = build_scene()
result = generate_2_5d_grid(points, labels, spikes)

# adjust attribute names to whatever generate_2_5d_grid actually returns
print("total cells:", len(result.cells) if hasattr(result, "cells") else "??? inspect result shape")
print("spike stats: min=%s max=%s mean=%.3f nonzero=%d/%d" % (
    spikes.min(), spikes.max(), spikes.mean(), (spikes > 0).sum(), len(spikes)
))
```
```bash
python /tmp/repro_baseline.py
```

Record: total cell count, and critically **what fraction of the 24,700
points have `spikes > 0`**. If that fraction is small (e.g. under 5%), the
gating hypothesis just got strong direct support — the ~560-cell result and
the ~2% spike rate should roughly track each other.

---

## Phase 3 — The actual experiment: disable spike-gating

**Step 6: Same script, but force every point to spike, isolating gating as
the only variable.**

```python
# /tmp/repro_ungated.py
import numpy as np
from synthetic_lidar_data import build_scene
from grid_engine_module import generate_2_5d_grid  # adjust import

points, labels, spikes = build_scene()
spikes_forced = np.ones_like(spikes)  # force spikes=1 everywhere

result = generate_2_5d_grid(points, labels, spikes_forced)
print("total cells (spikes forced to 1):",
      len(result.cells) if hasattr(result, "cells") else "??? inspect result shape")
```
```bash
python /tmp/repro_ungated.py
```

**Step 7: Compare the three numbers side by side and report them exactly
like this (fill in real numbers):**

```
grid.py touch count (test_grid.py, ground truth) : 22,248
generate_2_5d_grid, real spikes (Step 5)          : ???
generate_2_5d_grid, spikes forced to 1 (Step 6)   : ???
```

---

## Phase 4 — Interpret (still no code changes yet)

Use this decision tree on the Step 7 numbers:

- **If the forced-spike number lands near 22,248** → hypothesis confirmed:
  gating is being applied indiscriminately, including on what should be a
  full cold-start frame. The fix is a design decision, not just a code
  patch — surface this question rather than silently picking an answer:
  *should frame 0 always ingest unconditionally, with gating only kicking
  in for frame 1 onward?* Wait for that decision before editing `grid.py`
  or `generate_2_5d_grid()`.

- **If the forced-spike number is still far below 22,248** → gating isn't
  the (only) cause. Don't guess further — instead diff the cell-touch logic
  in `grid.py` (Step 4 path) against whatever `generate_2_5d_grid()` does
  with the same points (Step 5/6 path) line by line, since something else
  in the handoff function is dropping cells independent of spikes.

- **If the real-spike number (Step 5) already roughly equals 22,248** →
  the original 560-cell pipeline report itself was wrong/stale (bad build,
  wrong scene seed, etc.) rather than a gating bug — re-run the original
  `run_full_pipeline.py` script fresh and see if 560 reproduces at all.

---

## Phase 5 — Final report format

Regardless of outcome, produce a short written report with exactly these
sections — don't fix anything beyond what's explicitly approved:

1. **Gating location & condition** (from Phase 1, Step 3)
2. **Three-number comparison table** (from Phase 3, Step 7)
3. **Which branch of the Phase 4 decision tree matched**
4. **Task 0 status** — done / not done, with evidence
5. **Out-of-range (`r > 100`) test status** — exists / missing
6. **Recommended next action** — phrased as a question/decision for the
   human (e.g. "confirm cold-start frames should bypass gating entirely")
   rather than a code change already made.

Do not modify `grid.py`, `radial_filter.py`, or `generate_2_5d_grid()` as
part of this investigation — only the throwaway `/tmp/repro_*.py` scripts.
Any actual fix should be a separate, explicitly-approved follow-up step.
