"""Inference-timestep sweep on a trained PointNet2SNN checkpoint (no training).

    python scripts/a4_tsweep.py --ckpt runs/a4quick_pointnet2_snn_s0/best.pt --T 1 2 4

For each T: test mIoU / per-class IoU on all test scans (same sampled points for every T: workers 0,
fixed seed), and the A1 EnergyMeter on every `--energy-every`-th scan (mean per frame).
The checkpoint was trained with train_T=1. Writes results/a4/tsweep.json.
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
from avrlm.energy import EnergyMeter  # noqa: E402
from avrlm.train import CLASSES, TorchFrames, build_model, confusion, iou_from_conf  # noqa: E402

KEYS = ("snn_mac", "snn_ac", "snn_neuron_updates", "snn_weight_reads", "snn_membrane_accesses", "ann_mac",
        "snn_energy_ops_pJ", "snn_energy_mem_pJ", "ann_energy_ops_pJ", "ann_energy_mem_pJ", "mean_firing_rate")


@torch.no_grad()
def run_T(model, ds, T, device, energy_every):
    model.infer_T = T
    model.eval()
    cm, energies = np.zeros((3, 3), np.int64), []
    for i in range(len(ds)):
        x, y = ds[i]
        x = x.unsqueeze(0).to(device)
        meter = EnergyMeter(model) if i % energy_every == 0 else None
        pred = model(x).sum(0).argmax(1)[0].cpu().numpy()
        if meter is not None:
            energies.append(meter.report()["totals"])
            meter.detach()
        cm += confusion(pred, y.numpy())
    iou, miou = iou_from_conf(cm)
    e = {k: None if energies[0][k] is None else float(np.mean([t[k] for t in energies])) for k in KEYS}   # ANN: no firing rate
    e["snn_over_ann_ops"] = e["snn_energy_ops_pJ"] / e["ann_energy_ops_pJ"]
    e["snn_over_ann_mem"] = e["snn_energy_mem_pJ"] / e["ann_energy_mem_pJ"]
    return {"T": T, "miou": miou, "iou": dict(zip(CLASSES, [None if np.isnan(v) else float(v) for v in iou])),
            "energy_frames": len(energies), "energy_per_frame_mean": e}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/a4_pointnet2.yaml")
    ap.add_argument("--ckpt", default="runs/a4quick_pointnet2_snn_s0/best.pt")
    ap.add_argument("--T", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--energy-every", type=int, default=50)
    ap.add_argument("--out", default="results/a4/tsweep.json")
    ap.add_argument("--no-tf32", action="store_true", help="full fp32 convolutions/matmuls on the GPU")
    a = ap.parse_args()
    if a.no_tf32:
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    cfg = yaml.safe_load(open(a.config))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg).to(device)
    model.load_state_dict(torch.load(a.ckpt, map_location=device, weights_only=True))
    rows, t0 = [], time.time()
    for T in a.T:
        ds = TorchFrames(KittiFormatDataset(cfg["data"]["root"], cfg["data"]["config"], split="test",
                                            num_points=cfg["data"]["num_points"], seed=cfg["seed"] + 2))
        rows.append(run_T(model, ds, T, device, a.energy_every))
        r = rows[-1]
        print(f"T={T}: mIoU {r['miou']:.4f} dyn {r['iou']['dynamic']:.3f} | E_mem SNN "
              f"{r['energy_per_frame_mean']['snn_energy_mem_pJ'] / 1e6:.0f} uJ, SNN/ANN mem "
              f"{r['energy_per_frame_mean']['snn_over_ann_mem']:.2f}, firing {r['energy_per_frame_mean']['mean_firing_rate']:.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump({"checkpoint": a.ckpt, "tf32": not a.no_tf32 and torch.backends.cudnn.allow_tf32, "config": a.config, "train_T": cfg["model"]["train_T"],
               "test_frames": len(ds), "eval_points": "sampled points, identical for every T (fixed seed, no workers)",
               "energy_note": "A1 EnergyMeter (32-bit constants), mean over every energy_every-th test scan; "
                              "geometry (FPS, ball query, 3-NN search) not counted; 3-NN blend counted "
                              "(snn_mac_parameter_free) only in runs made after it was added to the model "
                              "(results/a4/tsweep.json predates it and does not count it)",
               "energy_every": a.energy_every, "rows": rows, "minutes": (time.time() - t0) / 60,
               "created": time.strftime("%Y-%m-%d %H:%M:%S")}, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
