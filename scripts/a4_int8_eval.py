"""8-bit post-training quantisation accuracy (avrlm/quant.py) vs full fp32, same model, same scans.

    python scripts/a4_int8_eval.py --name kd --model pointnet2_snn --spike-levels 3 --T 1 \
        --ckpt runs/a4kd_w05_t2_pointnet2_snn_s0/best.pt
int8 weights (per output channel) and int8 analog layer inputs (per layer, calibrated on 20 evenly
spaced VALIDATION scans, never test); spike counts are exact; geometry, BN shift, membranes in fp32.
Test: the 500 scans / sampled points of every eval_*.json, TF32 off. Appends to results/a4/int8.json.
"""
import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from avrlm.data import KittiFormatDataset  # noqa: E402
from avrlm.quant import ActQuant, quantize_weights_  # noqa: E402
from avrlm.train import CLASSES, TorchFrames, confusion, iou_from_conf  # noqa: E402
from scripts.a4_twin_compare import load  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", required=True, choices=["pointnet2_snn", "pointnet2_ann"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--spike-levels", type=int, default=1)
    ap.add_argument("--T", type=int, default=1)
    ap.add_argument("--calib-scans", type=int, default=20)
    ap.add_argument("--out", default="results/a4/int8.json")
    a = ap.parse_args()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = yaml.safe_load(open("configs/a4_pointnet2.yaml"))
    cfg["model"]["spike_levels"] = a.spike_levels
    dev = torch.device("cuda")
    t0 = time.time()
    fp = load(cfg, a.model, a.ckpt, dev)
    fp.infer_T = a.T
    q = quantize_weights_(copy.deepcopy(fp)).eval()
    q.infer_T = a.T
    aq = ActQuant(q)
    val = TorchFrames(KittiFormatDataset(cfg["data"]["root"], cfg["data"]["config"], split="val",
                                         num_points=cfg["data"]["num_points"], seed=cfg["seed"] + 1))
    cal = np.linspace(0, len(val) - 1, a.calib_scans).round().astype(int)
    with torch.no_grad(), aq.calibrating():
        for i in cal:
            q(val[int(i)][0].unsqueeze(0).to(dev))
    aq.enable()
    ds = TorchFrames(KittiFormatDataset(cfg["data"]["root"], cfg["data"]["config"], split="test",
                                        num_points=cfg["data"]["num_points"], seed=cfg["seed"] + 2))
    cm = {"fp32": np.zeros((3, 3), np.int64), "int8": np.zeros((3, 3), np.int64)}
    changed, n = 0, 0
    with torch.no_grad():
        for i in range(len(ds)):
            x, y = ds[i]
            x = x.unsqueeze(0).to(dev)
            pf = fp(x).sum(0).argmax(1)[0].cpu().numpy()
            pq = q(x).sum(0).argmax(1)[0].cpu().numpy()
            cm["fp32"] += confusion(pf, y.numpy())
            cm["int8"] += confusion(pq, y.numpy())
            changed += int((pf != pq).sum())
            n += len(pf)
            if i % 100 == 0:
                print(f"{a.name}: scan {i}/{len(ds)} ({time.time() - t0:.0f}s)", flush=True)
    res = {}
    for k, c in cm.items():
        iou, miou = iou_from_conf(c)
        res[k] = {"miou": miou, "iou": dict(zip(CLASSES, [None if np.isnan(v) else float(v) for v in iou]))}
    row = {"name": a.name, "model": a.model, "checkpoint": a.ckpt, "spike_levels": a.spike_levels, "T": a.T,
           "fp32": res["fp32"], "int8": res["int8"], "miou_drop": res["fp32"]["miou"] - res["int8"]["miou"],
           "dynamic_drop": res["fp32"]["iou"]["dynamic"] - res["int8"]["iou"]["dynamic"],
           "argmax_changed_fraction": changed / n, "quantised_analog_layers": len(aq.scales),
           "calibration": f"{a.calib_scans} evenly spaced validation scans", "tf32": False,
           "minutes": (time.time() - t0) / 60, "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    allr = json.load(open(a.out)) if os.path.exists(a.out) else {"method": __doc__.strip().splitlines()[0], "rows": []}
    allr["rows"] = [r for r in allr["rows"] if r["name"] != a.name] + [row]
    json.dump(allr, open(a.out, "w"), indent=2)
    print(f"{a.name}: fp32 {res['fp32']['miou']:.4f} -> int8 {res['int8']['miou']:.4f} (drop {row['miou_drop']:.4f}); "
          f"dynamic {res['fp32']['iou']['dynamic']:.3f} -> {res['int8']['iou']['dynamic']:.3f}")
