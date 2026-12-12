"""A2 data check (docs/v2/SPEC.md): frames per split, moving-instance counts, class statistics,
median point counts, and a bird's-eye plot of 3 test frames for eyeballing the moving labels.

    python scripts/check_data.py --root data/semanticposs/dataset            # everything
    python scripts/check_data.py --root ... --seq 01                          # one sequence (resumable)
Per-sequence results are cached in results/a2/parts/; the final step merges them into
results/a2/class_stats.json, results/a2/moving_label_stats.json and results/a2/moving_frames.png.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from avrlm.data import KittiFormatDataset, read_scan, sample_points  # noqa: E402

LABELS = (0, 1, 2, 255)
NAMES = {0: "drivable", 1: "static", 2: "dynamic", 255: "ignore"}
SEM = {4: "person", 5: "2+ person", 6: "rider", 7: "car", 21: "bike"}
PLOT = (50, 250, 450)          # frame indices of the test sequence shown in the plot


def run_sequence(ds, seq, part):
    """Per-frame label counts and point counts, moving instances, plot frames -> parts/<seq>.npz."""
    names = ds.names[seq]
    mv = ds.moving(seq)
    counts = np.zeros((len(names), len(LABELS)), np.int64)
    raw_n, vox_n, plot = np.zeros(len(names), int), np.zeros(len(names), int), {}
    rng = np.random.default_rng(0)
    for f, name in enumerate(names):
        pts, sem, inst = read_scan(os.path.join(ds.root, seq), name)
        lab = ds.lut[sem]
        for s_id, i_id in mv.get(f, ()):
            lab[(sem == s_id) & (inst == i_id)] = 2
        counts[f] = [(lab == k).sum() for k in LABELS]
        raw_n[f] = len(pts)
        vox_n[f] = sample_points(pts, ds.samp["crop_m"], ds.samp["voxel_m"], 1, rng)[1]
        if f in PLOT:
            plot[f"xy_{f}"], plot[f"lab_{f}"] = pts[:, :2], lab.astype(np.uint8)
    moving = {}
    for f, keys in mv.items():
        for s_id, i_id in keys:
            d = moving.setdefault(SEM[s_id], {"instances": set(), "instance_frames": 0})
            d["instances"].add(i_id)
            d["instance_frames"] += 1
    moving = {c: {"moving_instances": len(d["instances"]), "moving_instance_frames": d["instance_frames"]}
              for c, d in sorted(moving.items())}
    np.savez(part, counts=counts, raw_n=raw_n, vox_n=vox_n, names=np.array(names),
             moving=json.dumps(moving), **plot)
    return moving


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/semanticposs/dataset")
    ap.add_argument("--config", default="configs/remap_semposs.yaml")
    ap.add_argument("--out", default="results/a2")
    ap.add_argument("--seq", default=None, help="process only this sequence (then stop)")
    a = ap.parse_args()
    parts = os.path.join(a.out, "parts")
    os.makedirs(parts, exist_ok=True)

    splits = {s: KittiFormatDataset(a.root, a.config, split=s) for s in ("train", "val", "test", "test_static")}
    ds_all = splits["train"]
    ds_all.names.update(splits["test"].names)
    ds_all.names.update(splits["test_static"].names)
    seqs = sorted(ds_all.names)
    for seq in ([a.seq] if a.seq else seqs):
        part = os.path.join(parts, f"{seq}.npz")
        if not os.path.exists(part):
            print(seq, run_sequence(ds_all, seq, part), flush=True)
    if a.seq:
        return
    P = {seq: np.load(os.path.join(parts, f"{seq}.npz")) for seq in seqs}

    cfg = ds_all.cfg
    class_stats = {"config": a.config, "splits": {}}
    for name, ds in splits.items():
        rows = list(ds.items)
        c = sum(P[s]["counts"][f] for s, f in rows)
        raw = np.array([P[s]["raw_n"][f] for s, f in rows])
        vox = np.array([P[s]["vox_n"][f] for s, f in rows])
        lab_tot = c[:3].sum()
        class_stats["splits"][name] = {
            "frames": len(rows), "sequences": sorted({s for s, _ in rows}),
            "points": {NAMES[k]: int(v) for k, v in zip(LABELS, c)},
            "fraction_of_labelled": {NAMES[k]: float(c[i] / lab_tot) for i, k in enumerate(LABELS[:3])},
            "median_points_raw": float(np.median(raw)),
            "median_points_after_crop_voxel": float(np.median(vox)),
            "frames_below_num_points": int((vox < ds.samp["num_points"]).sum()),
        }
        print(f"{name}: {len(rows)} frames, median {np.median(raw):.0f} raw / {np.median(vox):.0f} after "
              f"crop+voxel, dynamic {c[2] / lab_tot:.3%} of labelled points")

    moving_stats = {"config": a.config, "rule": cfg["moving"],
                    "sequences": {s: json.loads(str(P[s]["moving"])) for s in seqs}}
    total = {}
    for v in moving_stats["sequences"].values():
        for c, d in v.items():
            total[c] = total.get(c, 0) + d["moving_instances"]
    moving_stats["total_moving_instances"] = total
    print("moving instances:", total)
    json.dump(class_stats, open(os.path.join(a.out, "class_stats.json"), "w"), indent=2)
    json.dump(moving_stats, open(os.path.join(a.out, "moving_label_stats.json"), "w"), indent=2)

    test = cfg["splits"]["test"][0]
    frames = [f for f in PLOT if f"xy_{f}" in P[test]]
    if not frames:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {0: "#c8c8c8", 1: "#4a7ab0", 2: "#d6402b", 255: "#eeeeee"}
    fig, axes = plt.subplots(1, len(frames), figsize=(7.2, 2.8))
    for j, (ax, f) in enumerate(zip(np.atleast_1d(axes), frames)):
        xy, lab = P[test][f"xy_{f}"], P[test][f"lab_{f}"]
        near = np.hypot(xy[:, 0], xy[:, 1]) < 30
        for k in LABELS[::-1]:
            m = near & (lab == k)
            ax.scatter(xy[m, 0], xy[m, 1], s=2.0 if k == 2 else 0.2, c=colors[k], lw=0,
                       label=NAMES[k] if j == 0 else None)
        ax.set_title(f"seq {test}, scan {P[test]['names'][f]}", fontsize=8, loc="left")
        ax.set_aspect("equal")
        ax.tick_params(labelsize=7)
        ax.set_xlabel("x (m)", fontsize=7)
    np.atleast_1d(axes)[0].set_ylabel("y (m)", fontsize=7)
    fig.legend(loc="lower center", ncol=4, fontsize=7, markerscale=6, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(os.path.join(a.out, "moving_frames.png"), dpi=200)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
