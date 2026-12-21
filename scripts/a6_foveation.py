"""A6 foveation experiment on saved predictions (CPU only, no network run).

  python scripts/a6_foveation.py prepare            # reproduce the eval sampling -> runs/a6_samples.npz
  python scripts/a6_foveation.py run --part 0 --parts 3
  python scripts/a6_foveation.py merge              # -> results/a6/foveation.json, results/a6/foveation.png

Predictions come from scripts/a4_eval_variant.py (runs/eval_<name>.npz: label, pred_T*, conf_T*, the
test scans of seq 02 in order, N sampled points each). The sampled points are reproduced here with the
same dataset settings and seed (cfg seed + 2), and checked against the saved labels.
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from avrlm.data import KittiFormatDataset, read_scan  # noqa: E402
from avrlm.mapping.foveation import choose, evaluate_scan, parent_scores, summarise  # noqa: E402

CFG = "configs/a4_pointnet2.yaml"
MODELS = {"kd": "runs/eval_kd.npz", "base": "runs/eval_base.npz"}
POLICIES = ["semantic", "uncertainty", "nearest", "random", "oracle"]
BUDGETS = [0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 1.0]
FRAME_STEP = 5                       # every 5th test scan (100 of 500)
OUT = "results/a6"


def dataset():
    cfg = yaml.safe_load(open(CFG))
    return cfg, KittiFormatDataset(cfg["data"]["root"], cfg["data"]["config"], split="test",
                                   num_points=cfg["data"]["num_points"], seed=cfg["seed"] + 2)


def prepare():
    cfg, ds = dataset()
    n = cfg["data"]["num_points"]
    idx = np.zeros((len(ds), n), np.int32)
    lab = np.zeros((len(ds), n), np.uint8)
    t0 = time.time()
    for i in range(len(ds)):
        it = ds[i]
        idx[i], lab[i] = it["index"], it["labels"]
        if i % 100 == 0:
            print(f"{i}/{len(ds)} {time.time() - t0:.0f}s", flush=True)
    saved = np.load(MODELS["kd"])["label"].reshape(len(ds), n)
    agree = float((saved == lab).mean())
    print("label agreement with eval_kd.npz:", agree)
    if agree != 1.0:
        raise SystemExit("sampling not reproduced; stop")
    np.savez_compressed("runs/a6_samples.npz", index=idx)


def run(part, parts):
    cfg, ds = dataset()
    idx = np.load("runs/a6_samples.npz")["index"]
    n = idx.shape[1]
    preds = {}
    for m, path in MODELS.items():
        d = np.load(path)
        preds[m] = (d["pred_T1"].reshape(-1, n), d["conf_T1"].reshape(-1, n).astype(np.float32))
    frames = list(range(0, len(ds), FRAME_STEP))[part::parts]
    rng = np.random.default_rng(1234 + part)
    rows = {}
    t0 = time.time()
    for f in frames:
        seq, fi = ds.items[f]
        scan = read_scan(os.path.join(ds.root, seq), ds.names[seq][fi])
        pts, lab = ds.full_labels(f, scan)
        valid = lab != 255
        ref_xyz, ref_lab = pts[valid, :3].astype(np.float64), lab[valid]
        sxyz = pts[idx[f], :3].astype(np.float64)
        gt_s = lab[idx[f]]
        for m, (P, C) in preds.items():
            pred, conf = P[f].astype(np.int64), C[f]
            uk, sig = parent_scores(sxyz, pred, conf)
            _, sig_gt = parent_scores(sxyz, np.where(gt_s == 255, 0, gt_s), conf)
            for pol in POLICIES:
                for b in BUDGETS:
                    if pol != "semantic" and b in (0.0, 1.0):
                        continue                         # identical for every policy; stored once
                    keys = choose(uk, sig, pol, b, rng=rng, oracle_dyn=sig_gt["dyn"])
                    r = evaluate_scan(ref_xyz, ref_lab, sxyz, pred, keys)
                    rows.setdefault(f"{m}|{pol}|{b}", []).append(r)
        print(f"frame {f} done {time.time() - t0:.0f}s", flush=True)
    os.makedirs(f"{OUT}/parts", exist_ok=True)
    json.dump({"frames": frames, "rows": rows}, open(f"{OUT}/parts/part{part}.json", "w"))


def merge():
    parts = [json.load(open(p)) for p in sorted(glob.glob(f"{OUT}/parts/part*.json"))]
    rows, frames = {}, []
    for p in parts:
        frames += p["frames"]
        for k, v in p["rows"].items():
            rows.setdefault(k, []).extend(v)
    res = {}
    for k, v in rows.items():
        m, pol, b = k.split("|")
        res.setdefault(m, {}).setdefault(pol, {})[b] = summarise(v)
    for m in res:                                         # budgets 0 and 1 are policy-independent
        for pol in POLICIES:
            res[m].setdefault(pol, {})
            for b in ("0.0", "1.0"):
                res[m][pol][b] = res[m]["semantic"][b]
    out = {"what": "near-zone (<= 10 m) 2.5D map quality vs refinement budget; reference = all valid points "
                   "with ground-truth labels at 5 cm; predicted map = sampled points with model labels at T=1",
           "frames": sorted(frames), "frame_step": FRAME_STEP, "budgets": BUDGETS, "policies": POLICIES,
           "models": MODELS, "results": res,
           "notes": ["budget = fraction of occupied near-zone 50 cm cells refined to 5 cm; 1.0 = v1 AVRLM (all)",
                     "oracle uses ground-truth moving points (upper bound, not available at run time)",
                     "random uses a fixed seed per part", "network energy is not part of this result: same "
                     "network run for every policy; the saving is in map cells (memory) and map-building work"]}
    json.dump(out, open(f"{OUT}/foveation.json", "w"), indent=2)
    for m in res:
        print(m)
        for pol in POLICIES:
            print(f"  {pol:12s}", " ".join(f"{b}:{res[m][pol][str(b)]['iou_dynamic']:.3f}/"
                                           f"{res[m][pol][str(b)]['fine_cells_per_scan']:.0f}" for b in BUDGETS))
    plot(out)


def plot(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    res = out["results"]["kd"]
    full = res["semantic"]["1.0"]["fine_cells_per_scan"]
    style = {"semantic": ("#d95f02", "-", "o"), "uncertainty": ("#7570b3", "-", "s"),
             "nearest": ("#1b9e77", "--", "^"), "random": ("#666666", ":", "x"),
             "oracle": ("#999999", "-.", "")}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for pol in out["policies"]:
        c, ls, mk = style[pol]
        xs = [res[pol][str(b)]["fine_cells_per_scan"] / full * 100 for b in out["budgets"]]
        axes[0].plot(xs, [res[pol][str(b)]["iou_dynamic"] for b in out["budgets"]], color=c, ls=ls, marker=mk,
                     ms=4, lw=1.2, label=pol)
        axes[1].plot(xs, [res[pol][str(b)]["height_mae_dynamic_m"] * 100 for b in out["budgets"]], color=c, ls=ls,
                     marker=mk, ms=4, lw=1.2)
    axes[0].set_ylabel("moving-object cell IoU", fontsize=8)
    axes[1].set_ylabel("height error on moving objects (cm)", fontsize=8)
    for ax in axes:
        ax.set_xlabel("5 cm cells stored (% of refine-all)", fontsize=8)
        ax.tick_params(labelsize=7)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(f"{OUT}/foveation.png", dpi=300)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "run", "merge"])
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    a = ap.parse_args()
    {"prepare": prepare, "merge": merge}.get(a.cmd, lambda: run(a.part, a.parts))()
