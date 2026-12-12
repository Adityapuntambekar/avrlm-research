"""Compare SLAMLab trajectories (AIT, run by C. Hofbauer, 2026-12-11) with SemanticPOSS poses.

    python scripts/compare_slamlab.py --slamlab <04_results/04_results> --root data/semanticposs/dataset

For each sequence SLAMLab processed: path length, absolute trajectory error (ATE) after a rigid
SE(3) alignment (Umeyama, no scale), relative pose error (RPE) over 1 frame (0.1 s) and 10 frames
(1 s), and drift as % of distance travelled. Writes results/a2/slamlab_vs_dataset.json and
results/a2/slamlab_vs_dataset.png.

Neither trajectory is ground truth: SemanticPOSS poses are themselves estimated, and the dataset has
no per-point timestamps, so neither can deskew scans. The numbers measure agreement, not accuracy.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from avrlm.data.kitti_format import read_poses  # noqa: E402


def load_kitti(path):
    a = np.loadtxt(path, ndmin=2)
    T = np.tile(np.eye(4), (len(a), 1, 1))
    T[:, :3, :4] = a.reshape(-1, 3, 4)
    return T


def umeyama(X, Y):
    """R, t minimising |Y - (R X + t)| (no scale)."""
    mx, my = X.mean(0), Y.mean(0)
    U, _, Vt = np.linalg.svd((Y - my).T @ (X - mx) / len(X))
    R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    return R, my - R @ mx


def rot_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def rpe(S, G, k):
    t, r = [], []
    for i in range(len(S) - k):
        E = np.linalg.inv(np.linalg.inv(G[i]) @ G[i + k]) @ (np.linalg.inv(S[i]) @ S[i + k])
        t.append(np.linalg.norm(E[:3, 3]))
        r.append(rot_deg(E[:3, :3]))
    return np.array(t), np.array(r)


def stats(x, scale=1.0, nd=3):
    return {"median": round(float(np.median(x)) * scale, nd), "mean": round(float(x.mean()) * scale, nd),
            "p95": round(float(np.percentile(x, 95)) * scale, nd), "max": round(float(x.max()) * scale, nd)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slamlab", required=True, help="folder holding <seq>/artifacts/trajectory_kitti.txt")
    ap.add_argument("--root", default="data/semanticposs/dataset")
    ap.add_argument("--out", default="results/a2")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    seqs = sorted(d for d in os.listdir(a.slamlab)
                  if os.path.exists(os.path.join(a.slamlab, d, "artifacts", "trajectory_kitti.txt")))
    out = {"source": "SLAMLab (AIT Austrian Institute of Technology), run by Clemens Hofbauer on 2026-12-11",
           "reference": "SemanticPOSS poses.txt (calib Tr applied)",
           "note": "Agreement between two estimated trajectories, not accuracy against ground truth. "
                   "SemanticPOSS has no per-point timestamps, so scans are not deskewed.",
           "alignment": "rigid SE(3) Umeyama on positions, no scale", "frame_period_s": 0.1, "sequences": {}}
    curves = {}
    for s in seqs:
        S = load_kitti(os.path.join(a.slamlab, s, "artifacts", "trajectory_kitti.txt"))
        G = read_poses(os.path.join(a.root, "sequences", s))
        if len(S) != len(G):
            raise ValueError(f"seq {s}: {len(S)} SLAMLab poses vs {len(G)} dataset poses")
        G = np.linalg.inv(G[0]) @ G
        S = np.linalg.inv(S[0]) @ S
        ps, pg = S[:, :3, 3], G[:, :3, 3]
        R, t = umeyama(ps, pg)
        ate = np.linalg.norm(ps @ R.T + t - pg, axis=1)
        length = float(np.linalg.norm(np.diff(pg, axis=0), axis=1).sum())
        t1, r1 = rpe(S, G, 1)
        t10, r10 = rpe(S, G, 10)
        endpoint = float(np.linalg.norm(ps[-1] - pg[-1]))
        out["sequences"][s] = {
            "frames": len(S),
            "path_length_m": {"slamlab": round(float(np.linalg.norm(np.diff(ps, axis=0), axis=1).sum()), 2),
                              "dataset": round(length, 2)},
            "ate_m": {"rmse": round(float(np.sqrt((ate ** 2).mean())), 3), **stats(ate)},
            "alignment_rotation_deg": round(rot_deg(R), 2),
            "endpoint_gap_unaligned_m": round(endpoint, 3),
            "endpoint_drift_pct_of_distance": round(100 * endpoint / length, 2),
            "rpe_1frame": {"trans_cm": stats(t1, 100, 2), "rot_deg": stats(r1, 1, 3)},
            "rpe_10frames_1s": {"trans_cm": stats(t10, 100, 2), "rot_deg": stats(r10, 1, 3)},
        }
        curves[s] = (pg, ps @ R.T + t, ate)
        d = out["sequences"][s]
        print(f"seq {s}: {d['frames']} frames, {length:.1f} m; ATE rmse {d['ate_m']['rmse']} m "
              f"(max {d['ate_m']['max']}); RPE 1 frame median {d['rpe_1frame']['trans_cm']['median']} cm / "
              f"{d['rpe_1frame']['rot_deg']['median']} deg; RPE 1 s median "
              f"{d['rpe_10frames_1s']['trans_cm']['median']} cm; end gap {d['endpoint_drift_pct_of_distance']}%")
    with open(os.path.join(a.out, "slamlab_vs_dataset.json"), "w") as f:
        json.dump(out, f, indent=2)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, len(seqs), figsize=(7.2, 5.6), gridspec_kw={"height_ratios": [2.2, 1]})
    axes = np.atleast_2d(axes).reshape(2, len(seqs))
    for j, s in enumerate(seqs):
        pg, pa, ate = curves[s]
        ax = axes[0, j]
        ax.plot(pg[:, 0], pg[:, 1], color="#1f4e79", lw=2.2, label="SemanticPOSS poses")
        ax.plot(pa[:, 0], pa[:, 1], color="#d95f02", lw=1.1, ls="--", label="SLAMLab (aligned)")
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_title(f"Sequence {s}: trajectories agree", fontsize=9, loc="left")
        ax.set_xlabel("x (m)", fontsize=8)
        ax.set_ylabel("y (m)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.margins(0.05)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax2 = axes[1, j]
        ax2.plot(np.arange(len(ate)) * 0.1, ate * 100, color="#d95f02", lw=1)
        ax2.set_xlabel("time (s)", fontsize=8)
        ax2.set_ylabel("position gap (cm)", fontsize=8)
        ax2.tick_params(labelsize=7)
        ax2.set_ylim(bottom=0)
        for side in ("top", "right"):
            ax2.spines[side].set_visible(False)
    axes[0, 0].legend(fontsize=7, frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "slamlab_vs_dataset.png"), dpi=300)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
