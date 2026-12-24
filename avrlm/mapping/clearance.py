"""A7.1: does 5 cm detail matter for driving? Free space and outline of moving objects (NumPy + SciPy).

The height error of A6.1 says how tall a cell is, not where an object ends. Here the map is read the way
a planner reads it: every place where the map says "moving object" is blocked.
- truth: the 5 cm cells of the reference map (all valid points, ground-truth labels) labelled moving;
- map:   in refined parents, the occupied 5 cm cells labelled moving; in unrefined parents the WHOLE
         50 cm cell when its majority label is moving (a coarse cell has no finer shape to offer).
Both are sets of 5 cm cell centres; near zone (<= 10 m, per parent cell) only.

Measures, all distances cut at CAP_M so that a missed or invented object counts as CAP_M, not infinity:
- clearance error: probes = every true drivable 5 cm cell with a true or mapped moving object within
  CAP_M; |distance to the nearest mapped moving cell - distance to the nearest true one|;
- unsafe share: probes where the map promises at least UNSAFE_M more free space than there is;
- outline miss: distance from each true moving cell to the nearest mapped one (parts left out);
- outline bloat: distance from each mapped moving cell to the nearest true one (free space blocked).
"""
import numpy as np
from scipy.spatial import cKDTree

from avrlm.mapping.foveation import FINE, SUB, _key, cell_stats, fine_ij, near_parent_mask, parent_ij

CAP_M = 1.0
UNSAFE_M = 0.2
MOVING, DRIVABLE = 2, 0
_SUBS = np.stack(np.meshgrid(np.arange(SUB), np.arange(SUB), indexing="ij"), -1).reshape(-1, 2)


def _unkey(k):
    return np.stack([(k >> 21) - (1 << 20), (k & ((1 << 21) - 1)) - (1 << 20)], 1)


def _dist(query, region):
    if len(query) == 0:
        return np.zeros(0)
    if len(region) == 0:
        return np.full(len(query), CAP_M)
    return np.minimum(cKDTree(region).query(query, distance_upper_bound=CAP_M)[0], CAP_M)


def reference(ref_xyz, ref_lab):
    """(true moving cell centres, true drivable cell centres); the same for every policy of a scan."""
    near = near_parent_mask(parent_ij(ref_xyz[:, :2]))
    uk, _, lab = cell_stats(_key(fine_ij(ref_xyz[near, :2])), ref_xyz[near, 2], ref_lab[near])
    c = (_unkey(uk) + 0.5) * FINE
    return c[lab == MOVING], c[lab == DRIVABLE]


def moving_region(pred_xyz, pred_lab, refined_parent_keys):
    """5 cm cell centres the map blocks for moving objects."""
    pij = parent_ij(pred_xyz[:, :2])
    near = near_parent_mask(pij)
    pk, xyz, lab = _key(pij[near]), pred_xyz[near], pred_lab[near]
    in_ref = np.isin(pk, refined_parent_keys)
    out = []
    if in_ref.any():
        uk, _, m = cell_stats(_key(fine_ij(xyz[in_ref, :2])), xyz[in_ref, 2], lab[in_ref])
        out.append(_unkey(uk[m == MOVING]))
    if (~in_ref).any():
        uk, _, m = cell_stats(pk[~in_ref], xyz[~in_ref, 2], lab[~in_ref])
        out.append((_unkey(uk[m == MOVING])[:, None] * SUB + _SUBS).reshape(-1, 2))
    return (np.concatenate(out) + 0.5) * FINE if out else np.zeros((0, 2))


def evaluate_clearance(ref, pred_xyz, pred_lab, refined_parent_keys):
    """ref = reference(...). Returns sums and counts, so scans can be pooled."""
    true_mov, drivable = ref
    mapped = moving_region(pred_xyz, pred_lab, refined_parent_keys)
    d_true, d_map = _dist(drivable, true_mov), _dist(drivable, mapped)
    probe = (d_true < CAP_M) | (d_map < CAP_M)
    e = (d_map - d_true)[probe]
    miss, bloat = _dist(true_mov, mapped), _dist(mapped, true_mov)
    return {"probes": int(probe.sum()), "clear_abs": float(np.abs(e).sum()),
            "unsafe": int((e >= UNSAFE_M - 1e-9).sum()),
            "true_cells": len(true_mov), "miss": float(miss.sum()),
            "map_cells": len(mapped), "bloat": float(bloat.sum())}


def summarise_clearance(rows):
    s = {k: sum(r[k] for r in rows) for k in rows[0]}
    return {"clearance_mae_m": s["clear_abs"] / max(s["probes"], 1), "unsafe_share": s["unsafe"] / max(s["probes"], 1),
            "outline_miss_m": s["miss"] / max(s["true_cells"], 1), "outline_bloat_m": s["bloat"] / max(s["map_cells"], 1),
            "blocked_area_m2_per_scan": s["map_cells"] * FINE ** 2 / len(rows),
            "true_area_m2_per_scan": s["true_cells"] * FINE ** 2 / len(rows), "probes": s["probes"]}
