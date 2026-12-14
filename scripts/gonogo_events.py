"""A5 go/no-go: does feeding only ON events (what changed since the previous sweep) cut firing and
energy-with-memory a lot, while moving objects are still found?

    python scripts/gonogo_events.py --ckpt runs/a4quick_pointnet2_snn_s0/best.pt

For ~100 evenly spaced test scans t (seq 02): align scan t-1 into scan t's frame with the dataset
poses (inv(P_t) @ P_{t-1}), voxelise both at 0.1 m (same crop/voxel rule as sample_points), and
take ON points = points of scan t whose voxel was empty in aligned t-1 (OFF voxels are counted,
not fed). Run the trained checkpoint (eval, infer_T) on (a) the normal sampled scan and (b) the ON
points only (capped at N, never padded), with the A1 EnergyMeter on each forward.

Decision rule (fixed in advance): GO if mean energy-with-memory per frame on ON <= 1/5 of the full
scan AND >= 70% of ground-truth dynamic points fall in ON voxels. Otherwise NO-GO.
The checkpoint was trained on full scans, not events, so accuracy on the ON set is a lower bound.
Writes results/a5/gonogo_events.json and results/a5/gonogo_events.png.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from avrlm.data import KittiFormatDataset  # noqa: E402
from avrlm.data.kitti_format import MAX_VALID_RANGE_M, read_poses, read_scan, sample_points  # noqa: E402
from avrlm.energy import EnergyMeter  # noqa: E402
from avrlm.train import CLASSES, INTENSITY_SCALE, build_model, confusion, iou_from_conf  # noqa: E402


def valid_crop(xyz, crop_m):
    """Indices of finite points within the horizontal crop (as in sample_points)."""
    with np.errstate(invalid="ignore", over="ignore"):
        ok = np.isfinite(xyz).all(1) & (np.abs(xyz).max(1) < MAX_VALID_RANGE_M)
        return np.flatnonzero(ok & (np.hypot(xyz[:, 0], xyz[:, 1]) <= crop_m))


def voxel_keys(xyz, voxel_m):
    v = np.floor(xyz / voxel_m).astype(np.int64) + (1 << 20)   # 21 bits per axis, as sample_points
    return v[:, 0] << 42 | v[:, 1] << 21 | v[:, 2]


def align(prev_xyz, pose_prev, pose_cur):
    """Points of the previous scan expressed in the current scan's frame."""
    rel = np.linalg.inv(pose_cur) @ pose_prev
    return prev_xyz @ rel[:3, :3].T + rel[:3, 3]


def events(cur_xyz, prev_xyz_aligned, voxel_m, crop_m):
    """ON / OFF split between two scans already in the same frame.
    Returns (on_pt, on_first, n_off): on_pt marks every point of cur (bool, len(cur)) whose voxel is
    ON; on_first = indices of one point per ON voxel (the first, as sample_points keeps);
    n_off = voxels occupied in prev but empty in cur."""
    ci = valid_crop(cur_xyz, crop_m)
    pi = valid_crop(prev_xyz_aligned, crop_m)
    ck = voxel_keys(cur_xyz[ci], voxel_m)
    pk = np.unique(voxel_keys(prev_xyz_aligned[pi], voxel_m))
    on = ~np.isin(ck, pk)
    on_pt = np.zeros(len(cur_xyz), bool)
    on_pt[ci[on]] = True
    uk, first = np.unique(ck, return_index=True)
    first = np.sort(first)
    on_first = ci[first[on[first]]]
    n_off = int((~np.isin(pk, uk)).sum())
    return on_pt, on_first, n_off


def features(pts, crop_m):
    p = pts.astype(np.float32).copy()
    p[:, :3] /= crop_m
    p[:, 3] /= INTENSITY_SCALE
    return torch.from_numpy(p.T.copy()).unsqueeze(0)


@torch.no_grad()
def measure(model, x, device):
    """One eval forward with the A1 meter attached: (pred (N,), energy totals)."""
    meter = EnergyMeter(model)
    out = model(x.to(device))
    rep = meter.report()
    meter.detach()
    return out.sum(0).argmax(1)[0].cpu().numpy(), rep["totals"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/a4_pointnet2.yaml")
    ap.add_argument("--ckpt", default="runs/a4quick_pointnet2_snn_s0/best.pt")
    ap.add_argument("--frames", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/a5")
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.config))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg).to(device)
    model.load_state_dict(torch.load(a.ckpt, map_location=device, weights_only=True))
    model.eval()
    ds = KittiFormatDataset(cfg["data"]["root"], cfg["data"]["config"], split="test",
                            num_points=cfg["data"]["num_points"], seed=a.seed)
    seq = ds.items[0][0]
    assert all(s == seq for s, _ in ds.items), "expects a single test sequence"
    seq_dir = os.path.join(ds.root, seq)
    poses = read_poses(seq_dir)
    crop, vox, N = float(ds.samp["crop_m"]), float(ds.samp["voxel_m"]), int(ds.samp["num_points"])
    rng = np.random.default_rng(a.seed)
    ts = np.unique(np.linspace(1, len(ds.items) - 1, a.frames).round().astype(int))

    rows, cm_full, cm_on, cm_full_onvox = [], np.zeros((3, 3), np.int64), np.zeros((3, 3), np.int64), np.zeros((3, 3), np.int64)
    dyn_tot = dyn_in_on = 0
    t0 = time.time()
    for k, t in enumerate(ts):
        pts, lab = ds.full_labels(int(t))
        prev, _, _ = read_scan(seq_dir, ds.names[seq][t - 1])
        on_pt, on_first, n_off = events(pts[:, :3], align(prev[:, :3], poses[t - 1], poses[t]), vox, crop)

        inside = np.zeros(len(pts), bool)
        inside[valid_crop(pts[:, :3], crop)] = True
        dyn = inside & (lab == 2)
        dyn_tot += int(dyn.sum())
        dyn_in_on += int((dyn & on_pt).sum())

        idx_full, n_vox = sample_points(pts, crop, vox, N, rng)
        pred_f, e_f = measure(model, features(pts[idx_full], crop), device)
        cm_full += confusion(pred_f, lab[idx_full])
        cm_full_onvox += confusion(pred_f[on_pt[idx_full]], lab[idx_full][on_pt[idx_full]])

        idx_on = on_first if len(on_first) <= N else rng.choice(on_first, N, replace=False)
        if len(idx_on):
            pred_o, e_o = measure(model, features(pts[idx_on], crop), device)
            cm_on += confusion(pred_o, lab[idx_on])
        else:
            e_o = None
        g = lambda e, key: None if e is None else e[key]
        rows.append({
            "frame": int(t), "scan": ds.names[seq][t], "points_after_voxel": int(n_vox),
            "on_voxels": int(len(on_first)), "off_voxels": n_off, "on_points_fed": int(len(idx_on)),
            "full_points_fed": int(len(idx_full)),
            "dynamic_points": int(dyn.sum()), "dynamic_points_in_on": int((dyn & on_pt).sum()),
            "full": {k2: g(e_f, k2) for k2 in ("mean_firing_rate", "snn_energy_ops_pJ", "snn_energy_mem_pJ", "timesteps")},
            "on": {k2: g(e_o, k2) for k2 in ("mean_firing_rate", "snn_energy_ops_pJ", "snn_energy_mem_pJ", "timesteps")},
        })
        if k % 10 == 0:
            print(f"{k + 1}/{len(ts)} frame {t}: on {len(on_first)} / {n_vox} voxels, "
                  f"E_mem full {e_f['snn_energy_mem_pJ'] / 1e6:.0f} uJ on {(g(e_o, 'snn_energy_mem_pJ') or 0) / 1e6:.0f} uJ "
                  f"({time.time() - t0:.0f}s)", flush=True)

    mean = lambda side, key: float(np.mean([r[side][key] if r[side][key] is not None else 0.0 for r in rows]))
    e_full, e_on = mean("full", "snn_energy_mem_pJ"), mean("on", "snn_energy_mem_pJ")
    ratio = e_on / e_full
    recall = dyn_in_on / dyn_tot if dyn_tot else None
    frames_with_dyn = [r for r in rows if r["dynamic_points"] > 0]
    iou_f, miou_f = iou_from_conf(cm_full)
    iou_o, miou_o = iou_from_conf(cm_on)
    iou_fo, _ = iou_from_conf(cm_full_onvox)
    clean = lambda v: dict(zip(CLASSES, [None if np.isnan(x) else float(x) for x in v]))
    go = bool(ratio <= 0.2 and recall is not None and recall >= 0.7)
    out = {
        "question": "Feed only ON events (voxels newly occupied vs the pose-aligned previous sweep): "
                    "does energy with memory drop >= 5x while >= 70% of moving points are events?",
        "decision": "GO" if go else "NO-GO",
        "rule": {"energy_mem_ratio_max": 0.2, "dynamic_recall_min": 0.7},
        "energy_mem_ratio_on_over_full": ratio,
        "energy_ops_ratio_on_over_full": mean("on", "snn_energy_ops_pJ") / mean("full", "snn_energy_ops_pJ"),
        "dynamic_recall_in_on": recall,
        "dynamic_recall_in_on_mean_per_frame": float(np.mean([r["dynamic_points_in_on"] / r["dynamic_points"] for r in frames_with_dyn])) if frames_with_dyn else None,
        "mean_per_frame": {
            "full": {"points_fed": float(np.mean([r["full_points_fed"] for r in rows])),
                     "firing_rate": mean("full", "mean_firing_rate"),
                     "energy_ops_uJ": mean("full", "snn_energy_ops_pJ") / 1e6, "energy_mem_uJ": e_full / 1e6},
            "on": {"points_fed": float(np.mean([r["on_points_fed"] for r in rows])),
                   "firing_rate": mean("on", "mean_firing_rate"),
                   "energy_ops_uJ": mean("on", "snn_energy_ops_pJ") / 1e6, "energy_mem_uJ": e_on / 1e6},
            "on_voxels": float(np.mean([r["on_voxels"] for r in rows])),
            "off_voxels": float(np.mean([r["off_voxels"] for r in rows])),
            "points_after_voxel": float(np.mean([r["points_after_voxel"] for r in rows])),
        },
        "iou_full_scan": {"miou": miou_f, "iou": clean(iou_f)},
        "iou_on_points": {"miou": miou_o, "iou": clean(iou_o)},
        "iou_full_scan_restricted_to_on_voxels": clean(iou_fo),
        "notes": [
            "Checkpoint trained on full scans, not on events: accuracy on the ON set is a lower bound.",
            "Energy from avrlm/energy.py EnergyMeter (A1), one eval forward per input, infer_T timesteps; "
            "energy_mem includes weight reads and membrane accesses.",
            "Dynamic recall counts every raw ground-truth dynamic point inside the crop whose 0.1 m voxel is ON, pooled over frames.",
            "ON input = one point per ON voxel, capped at N (random subset), never padded; full input = sample_points as in training.",
            "IoU pooled over frames on the points fed (ignore label excluded).",
        ],
        "checkpoint": a.ckpt, "config": a.config, "sequence": seq, "frames": [int(t) for t in ts],
        "device": str(device), "torch": torch.__version__, "minutes": (time.time() - t0) / 60,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"), "per_frame": rows,
    }
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "gonogo_events.json"), "w") as f:
        json.dump(out, f, indent=2)
    plot(rows, out, os.path.join(a.out, "gonogo_events.png"))
    print(f"{out['decision']}: energy-with-memory ON/full = {ratio:.3f} (need <= 0.2); "
          f"dynamic recall in ON = {recall if recall is None else round(recall, 3)} (need >= 0.7); "
          f"dynamic IoU full {out['iou_full_scan']['iou']['dynamic']} vs ON {out['iou_on_points']['iou']['dynamic']}")


def plot(rows, out, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fr = [r["frame"] for r in rows]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].plot(fr, [r["full"]["snn_energy_mem_pJ"] / 1e6 for r in rows], label="full scan")
    ax[0].plot(fr, [(r["on"]["snn_energy_mem_pJ"] or 0) / 1e6 for r in rows], label="ON events only")
    ax[0].set(xlabel="test frame (seq 02)", ylabel="SNN energy with memory (uJ/frame)",
              title=f"ON/full = {out['energy_mem_ratio_on_over_full']:.3f} (GO needs <= 0.2)")
    ax[0].legend()
    d = [r for r in rows if r["dynamic_points"] > 0]
    ax[1].plot([r["frame"] for r in d], [r["dynamic_points_in_on"] / r["dynamic_points"] for r in d], "o", ms=3)
    ax[1].axhline(0.7, ls="--", c="gray")
    rc = out["dynamic_recall_in_on"]
    ax[1].set(xlabel="test frame (seq 02)", ylabel="moving points inside ON voxels", ylim=(0, 1.02),
              title=f"pooled recall = {rc:.3f} (GO needs >= 0.7)" if rc is not None else "no moving points")
    fig.suptitle(f"A5 go/no-go: {out['decision']}  (checkpoint trained on full scans)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)


if __name__ == "__main__":
    main()
