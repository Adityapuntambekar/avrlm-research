"""A6: spike/semantics-driven foveation of the variable-resolution 2.5D map (SPEC A6), NumPy only.

Map (ego frame, UGV at the origin, as in CLAUDE.md): a base grid of 50 cm cells. Inside the 10 m
near zone a parent cell can be refined into a 10 x 10 block of 5 cm sub-cells, decided per parent
cell (never half-refined). Sub-cell indices come from the parent's index plus the local offset, so the
fine grid shares the coarse grid's origin (no seam at 10 m).

A refinement POLICY picks which near-zone parent cells to refine under a budget (a fraction of the
occupied near-zone parent cells). v1 AVRLM refines all of them (budget 1.0).

Evaluation is against a reference map built from ALL valid points of the scan with ground-truth
labels, at 5 cm in the near zone. A reference fine cell is answered by the predicted map's fine cell
if its parent is refined and that fine cell is occupied, otherwise by the parent's coarse cell.
"""
import numpy as np

COARSE = 0.5
FINE = 0.05
SUB = 10                      # 0.5 / 0.05
NEAR_M = 10.0
N_CLASSES = 3
IGNORE = 255


def parent_ij(xy):
    return np.floor(xy / COARSE).astype(np.int64)


def fine_ij(xy):
    """Fine index = parent index * 10 + floor(local offset / 0.05); local offset in [0, 0.5)."""
    p = parent_ij(xy)
    local = xy - p * COARSE
    s = np.clip(np.floor(local / FINE).astype(np.int64), 0, SUB - 1)
    return p * SUB + s


def _key(ij):
    return (ij[:, 0] + (1 << 20)) << 21 | (ij[:, 1] + (1 << 20))


def near_parent_mask(ij):
    """Membership of a parent cell in the near zone, by the parent's centre distance (per cell)."""
    c = (ij + 0.5) * COARSE
    return np.hypot(c[:, 0], c[:, 1]) <= NEAR_M


def cell_stats(keys, z, lab):
    """Per unique key: max height and majority label over labels 0..2 (ignore excluded; -1 if none).
    Returns (uniq_keys sorted, zmax, label)."""
    uk, inv = np.unique(keys, return_inverse=True)
    zmax = np.full(len(uk), -np.inf)
    np.maximum.at(zmax, inv, z)
    ok = lab != IGNORE
    cnt = np.bincount(inv[ok] * N_CLASSES + lab[ok], minlength=len(uk) * N_CLASSES).reshape(len(uk), N_CLASSES)
    maj = np.where(cnt.sum(1) > 0, cnt.argmax(1), -1)
    return uk, zmax, maj


def lookup(table_keys, values, query, fill):
    pos = np.searchsorted(table_keys, query)
    pos = np.clip(pos, 0, max(len(table_keys) - 1, 0))
    hit = (len(table_keys) > 0) & (table_keys[pos] == query) if len(table_keys) else np.zeros(len(query), bool)
    out = np.full(len(query), fill, dtype=np.asarray(values).dtype if len(values) else float)
    if len(table_keys):
        out[hit] = values[pos[hit]]
    return out, hit


def parent_scores(xyz, pred, conf, conf_thr=0.7, spikes=None):
    """Per occupied near-zone parent cell: the signals a policy can use (no ground truth).
    spikes (optional): one spike count per point (mean over neurons), averaged over the cell's points."""
    ij = parent_ij(xyz[:, :2])
    near = near_parent_mask(ij)
    k = _key(ij[near])
    uk, inv = np.unique(k, return_inverse=True)
    n = np.bincount(inv, minlength=len(uk))
    dyn = np.bincount(inv, weights=(pred[near] == 2), minlength=len(uk))
    unc = np.bincount(inv, weights=(conf[near] < conf_thr), minlength=len(uk))
    cx = np.bincount(inv, weights=xyz[near, 0], minlength=len(uk)) / n
    cy = np.bincount(inv, weights=xyz[near, 1], minlength=len(uk)) / n
    sig = {"n": n, "dyn": dyn, "unc": unc, "dist": np.hypot(cx, cy)}
    if spikes is not None:
        sig["spk"] = np.bincount(inv, weights=spikes[near], minlength=len(uk)) / n
    return uk, sig


def choose(uk, sig, policy, budget, rng=None, oracle_dyn=None):
    """Keys of the parent cells to refine. budget = fraction of occupied near parents (0..1)."""
    m = int(round(budget * len(uk)))
    if m <= 0:
        return uk[:0]
    if m >= len(uk):
        return uk
    if policy == "all":
        return uk
    return np.sort(uk[ranking(uk, sig, policy, rng, oracle_dyn)[:m]])


def ranking(uk, sig, policy, rng=None, oracle_dyn=None):
    """Indices into uk, the cell to refine first at the front."""
    if policy == "nearest":
        order = np.argsort(sig["dist"], kind="stable")
    elif policy == "random":
        order = rng.permutation(len(uk))
    elif policy == "semantic":          # predicted moving points first, then uncertain points, then density
        order = np.lexsort((-sig["n"], -sig["unc"], -sig["dyn"]))
    elif policy == "uncertainty":
        order = np.lexsort((-sig["n"], -sig["unc"]))
    elif policy == "spike_density":     # SPEC A6: highest mean spike count first, then more points
        order = np.lexsort((-sig["n"], -sig["spk"]))
    elif policy == "oracle":            # upper bound: true moving points (not available at run time)
        order = np.lexsort((-sig["n"], -oracle_dyn))
    else:
        raise ValueError(policy)
    return order


def fine_cost(xyz, uk):
    """Occupied 5 cm cells of each parent cell in uk: what refining it stores (known at run time)."""
    ij = parent_ij(xyz[:, :2])
    near = near_parent_mask(ij)
    pairs = np.unique(np.stack([_key(ij[near]), _key(fine_ij(xyz[near, :2]))], 1), axis=0)
    return np.bincount(np.searchsorted(uk, pairs[:, 0]), minlength=len(uk))


def choose_fine(uk, cost, order, budget, skip):
    """Equal memory (SPEC A6): cells in rank order within budget * all near fine cells. A cell that does
    not fit ends the list (skip=False) or is passed over and smaller ones may still follow (skip=True)."""
    left, take = budget * cost.sum() + 1e-9, []
    for i in order:
        if cost[i] <= left:
            left -= cost[i]
            take.append(i)
        elif not skip:
            break
    return np.sort(uk[np.array(take, int)])


def evaluate_scan(ref_xyz, ref_lab, pred_xyz, pred_lab, refined_parent_keys):
    """Near-zone map quality of one scan. Returns counts so scans can be pooled."""
    # reference fine cells (near zone only)
    rij = parent_ij(ref_xyz[:, :2])
    rnear = near_parent_mask(rij)
    rf_keys = _key(fine_ij(ref_xyz[rnear, :2]))
    rf_uk, rf_z, rf_lab = cell_stats(rf_keys, ref_xyz[rnear, 2], ref_lab[rnear])
    # parent of each reference fine cell
    fi = np.stack([(rf_uk >> 21) - (1 << 20), (rf_uk & ((1 << 21) - 1)) - (1 << 20)], 1)
    par_keys = _key(np.floor_divide(fi, SUB))

    # predicted map
    pij = parent_ij(pred_xyz[:, :2])
    pnear = near_parent_mask(pij)
    pc_uk, pc_z, pc_lab = cell_stats(_key(pij[pnear]), pred_xyz[pnear, 2], pred_lab[pnear])
    refined_pts = np.isin(_key(pij[pnear]), refined_parent_keys)
    sel = np.flatnonzero(pnear)[refined_pts]
    pf_uk, pf_z, pf_lab = cell_stats(_key(fine_ij(pred_xyz[sel, :2])), pred_xyz[sel, 2], pred_lab[sel])

    # answer every reference fine cell
    is_ref = np.isin(par_keys, refined_parent_keys)
    f_lab, f_hit = lookup(pf_uk, pf_lab, rf_uk, -1)
    f_z, _ = lookup(pf_uk, pf_z, rf_uk, np.nan)
    c_lab, c_hit = lookup(pc_uk, pc_lab, par_keys, -1)
    c_z, _ = lookup(pc_uk, pc_z, par_keys, np.nan)
    use_f = is_ref & f_hit
    ans_lab = np.where(use_f, f_lab, c_lab)
    ans_z = np.where(use_f, f_z, c_z)
    answered = use_f | c_hit

    ok = (rf_lab >= 0) & answered
    out = {"ref_cells": int((rf_lab >= 0).sum()), "answered": int(ok.sum()),
           "correct": int((ans_lab[ok] == rf_lab[ok]).sum())}
    for c, name in enumerate(("drivable", "static", "dynamic")):
        t, p = rf_lab[ok] == c, ans_lab[ok] == c
        out[f"tp_{name}"], out[f"fp_{name}"], out[f"fn_{name}"] = int((t & p).sum()), int((~t & p).sum()), int((t & ~p).sum())
    # height error on cells that are obstacles in the reference (static or dynamic), answered
    obs = ok & (rf_lab >= 1) & np.isfinite(ans_z)
    out["height_abs_err_sum_obstacle"] = float(np.abs(ans_z[obs] - rf_z[obs]).sum())
    out["height_n_obstacle"] = int(obs.sum())
    dyn = ok & (rf_lab == 2) & np.isfinite(ans_z)
    out["height_abs_err_sum_dynamic"] = float(np.abs(ans_z[dyn] - rf_z[dyn]).sum())
    out["height_n_dynamic"] = int(dyn.sum())
    # memory: active cells stored
    far = ~pnear
    out["cells_coarse_near"] = int(len(pc_uk))
    out["cells_coarse_far"] = int(len(np.unique(_key(pij[far])))) if far.any() else 0
    out["cells_fine"] = int(len(pf_uk))
    out["parents_refined"] = int(len(refined_parent_keys))
    return out


def summarise(rows):
    """Pool per-scan counts into map metrics."""
    s = {k: sum(r[k] for r in rows) for k in rows[0]}
    res = {"label_accuracy": s["correct"] / max(s["answered"], 1),
           "coverage": s["answered"] / max(s["ref_cells"], 1)}
    ious = []
    for name in ("drivable", "static", "dynamic"):
        d = s[f"tp_{name}"] + s[f"fp_{name}"] + s[f"fn_{name}"]
        res[f"iou_{name}"] = s[f"tp_{name}"] / d if d else float("nan")
        ious.append(res[f"iou_{name}"])
    res["cell_miou"] = float(np.nanmean(ious))
    res["height_mae_obstacle_m"] = s["height_abs_err_sum_obstacle"] / max(s["height_n_obstacle"], 1)
    res["height_mae_dynamic_m"] = s["height_abs_err_sum_dynamic"] / max(s["height_n_dynamic"], 1)
    n = len(rows)
    res["cells_per_scan"] = (s["cells_coarse_near"] + s["cells_coarse_far"] + s["cells_fine"]) / n
    res["fine_cells_per_scan"] = s["cells_fine"] / n
    res["parents_refined_per_scan"] = s["parents_refined"] / n
    return res
