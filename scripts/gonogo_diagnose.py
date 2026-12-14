"""Diagnostic for the A5 go/no-go (not part of the decision): is the high ON fraction a pose bug or
real sweep-to-sweep resampling? For a few test scans, reports the ego step, the median nearest-
neighbour distance from scan t to scan t-1 with and without pose alignment, the ON fraction of
scan-t points at voxel sizes 0.1/0.2/0.5 m (aligned and unaligned), and the 0.1 m ON fraction by range.

    python scripts/gonogo_diagnose.py      -> results/a5/gonogo_diagnostic.json
"""
import json
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from avrlm.data.kitti_format import frame_names, read_poses, read_scan  # noqa: E402
from scripts.gonogo_events import align, events, valid_crop  # noqa: E402

SEQ_DIR, CROP, FRAMES = "data/semanticposs/dataset/sequences/02", 50.0, (51, 253, 454)

if __name__ == "__main__":
    names, P = frame_names(SEQ_DIR), read_poses(SEQ_DIR)
    rows = []
    for t in FRAMES:
        cur, _, _ = read_scan(SEQ_DIR, names[t])
        prev, _, _ = read_scan(SEQ_DIR, names[t - 1])
        c, p = cur[valid_crop(cur[:, :3], CROP), :3], prev[valid_crop(prev[:, :3], CROP), :3]
        pa = align(p, P[t - 1], P[t])
        r = np.hypot(c[:, 0], c[:, 1])
        on01 = events(c, pa, 0.1, CROP)[0]
        rows.append({
            "frame": t,
            "ego_step_m": float(np.linalg.norm((np.linalg.inv(P[t]) @ P[t - 1])[:3, 3])),
            "median_nn_cm_aligned": float(np.median(cKDTree(pa).query(c)[0]) * 100),
            "median_nn_cm_unaligned": float(np.median(cKDTree(p).query(c)[0]) * 100),
            "on_fraction": {f"{v}m_{k}": float(events(c, q, v, CROP)[0].mean())
                            for v in (0.1, 0.2, 0.5) for k, q in (("aligned", pa), ("unaligned", p))},
            "on_fraction_0.1m_by_range": {f"{a}-{b}m": float(on01[(r >= a) & (r < b)].mean())
                                          for a, b in ((0, 10), (10, 20), (20, 50))},
        })
    os.makedirs("results/a5", exist_ok=True)
    json.dump({"note": "diagnostic only, not used for the go/no-go decision", "sequence": "02", "rows": rows},
              open("results/a5/gonogo_diagnostic.json", "w"), indent=2)
    for row in rows:
        print(row)
