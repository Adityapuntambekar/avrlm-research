"""A7 step 3a, before any training (CPU): class counts for the loss weights, and the pre-check on sequence 08.

  python scripts/a7_semkitti_check.py   # -> results/a7/semkitti_class_stats.json, results/a7/semkitti_precheck.json
Rule (A7_PROTOCOL.md): fewer than 50 test scans with a moving object within 10 m = stop and ask.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from avrlm.data import KittiFormatDataset, read_scan  # noqa: E402
from avrlm.mapping.foveation import _key, parent_ij  # noqa: E402

KITTI = ("data/semantickitti/dataset", "configs/remap_semkitti.yaml")
POSS = ("data/semanticposs/dataset", "configs/remap_semposs.yaml")
GROUPS = {"moving vehicles": (252, 256, 257, 258, 259), "parked vehicles": (10, 13, 16, 18, 20),
          "moving people": (254,), "still people": (30,), "moving riders": (253, 255), "still riders": (31, 32),
          "bicycles and motorcycles without rider": (11, 15)}
NAMES = ("drivable", "static", "dynamic")


def near_stats(ds, items, outlier):
    """Within 10 m: ignored points, outliers, and 50 cm cells whose highest point is an ignored one."""
    n = ign = out = cells = top = 0
    imin, imax, isum, itot = np.inf, -np.inf, 0.0, 0
    for i in items:
        seq, f = ds.items[i]
        pts, sem, _ = read_scan(os.path.join(ds.root, seq), ds.names[seq][f])
        lab = ds.lut[sem]
        imin, imax = min(imin, float(pts[:, 3].min())), max(imax, float(pts[:, 3].max()))
        isum, itot = isum + float(pts[:, 3].sum(dtype=np.float64)), itot + len(pts)
        m = np.hypot(pts[:, 0], pts[:, 1]) <= 10
        n, ign = n + int(m.sum()), ign + int((lab[m] == 255).sum())
        out += int((sem[m] == outlier).sum()) if outlier is not None else 0
        _, inv = np.unique(_key(parent_ij(pts[m, :2].astype(np.float64))), return_inverse=True)
        o = np.lexsort((pts[m, 2], inv))                    # last of each cell = its highest point
        last = o[np.r_[np.flatnonzero(np.diff(inv[o])), len(o) - 1]]
        cells, top = cells + len(last), top + int((lab[m][last] == 255).sum())
    return {"scans": len(items), "points_within_10m": n, "ignored_share": ign / n,
            "outlier_share": out / n if outlier is not None else None, "cells_whose_top_point_is_ignored": top / cells,
            "intensity_min_mean_max": [imin, isum / itot, imax]}


def main():
    splits = {s: KittiFormatDataset(*KITTI, split=s) for s in ("train", "val", "test")}
    stats = {"config": KITTI[1], "splits": {}}
    for s, ds in splits.items():
        c = np.zeros(256, np.int64)
        for i in range(len(ds)):
            c += np.bincount(ds.full_labels(i)[1], minlength=256)
        t = int(c[:3].sum())
        stats["splits"][s] = {"frames": len(ds), "sequences": sorted({q for q, _ in ds.items}),
                              "points": {**{k: int(c[i]) for i, k in enumerate(NAMES)}, "ignore": int(c[255])},
                              "fraction_of_labelled": {k: float(c[i] / t) for i, k in enumerate(NAMES)}}
        print(s, len(ds), stats["splits"][s]["fraction_of_labelled"], flush=True)
    test = splits["test"]
    g = {k: {"scans": 0, "points": 0} for k in GROUPS}
    any_moving = 0
    for seq, f in test.items:
        pts, sem, _ = read_scan(os.path.join(test.root, seq), test.names[seq][f])
        q = sem[np.hypot(pts[:, 0], pts[:, 1]) <= 10]
        any_moving += bool((test.lut[q] == 2).any())
        for k, ids in GROUPS.items():
            c = int(np.isin(q, ids).sum())
            g[k]["points"] += c
            g[k]["scans"] += c > 0
    poss = KittiFormatDataset(*POSS, split="test")
    out = {"rule": "fewer than 50 test scans with a moving object within 10 m: stop and ask",
           "test_scans": len(test), "test_scans_with_moving_object_within_10m": any_moving, "go": any_moving >= 50,
           "within_10m_on_08": g, "semantickitti_08": near_stats(test, range(len(test)), 1),
           "semanticposs_02": near_stats(poss, range(0, len(poss), 5), None)}
    os.makedirs("results/a7", exist_ok=True)
    json.dump(stats, open("results/a7/semkitti_class_stats.json", "w"), indent=2)
    json.dump(out, open("results/a7/semkitti_precheck.json", "w"), indent=2)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
