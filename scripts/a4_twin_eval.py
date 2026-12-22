"""Evaluate one trained ANN twin (any seed) like results/a4/twin_compare.json, without the SNN parts.

    python scripts/a4_twin_eval.py --ckpt runs/a4quick_pointnet2_ann_s1/best.pt --out results/a4/twin_s1.json
Full fp32 accuracy on the 500 test scans (same sampling as every eval_*.json), and the twin's energy
counts in the split structure on the 10 energy scans (dense, 32/8 bit) with its measured non-zero-
input ops (zero-skipping). Output keys match twin_compare.json ("twin", "twin_energy_split_structure").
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
from avrlm.energy import CONSTANTS, CONSTANTS_INT8, EnergyMeter  # noqa: E402
from avrlm.models.pointnet2_snn import split_spiking_inputs  # noqa: E402
from avrlm.train import TorchFrames  # noqa: E402
from scripts.a4_tsweep import run_T  # noqa: E402
from scripts.a4_twin_compare import load  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = yaml.safe_load(open("configs/a4_pointnet2.yaml"))
    dev = torch.device("cuda")
    t0 = time.time()
    mk = lambda: TorchFrames(KittiFormatDataset(cfg["data"]["root"], cfg["data"]["config"], split="test",
                                                num_points=cfg["data"]["num_points"], seed=cfg["seed"] + 2))
    twin = load(cfg, "pointnet2_ann", a.ckpt, dev)
    acc = run_T(twin, mk(), 1, dev, 50)
    split = split_spiking_inputs(copy.deepcopy(twin)).eval()
    ds = mk()
    tots = {"fp32": [], "int8": []}
    with torch.no_grad():
        for f in json.load(open("results/a4/energy_compare.json"))["test_frames_used"]:
            x = ds[f][0].unsqueeze(0).to(dev)
            meter = EnergyMeter(split)
            split(x)
            for p, c in (("fp32", CONSTANTS), ("int8", CONSTANTS_INT8)):
                tots[p].append(meter.report(constants=c)["totals"])
            meter.detach()
    te = {}
    for p, ts in tots.items():
        mean = lambda k: float(np.mean([t[k] for t in ts]))
        te[p] = {"ann_energy_mem_uJ": mean("ann_energy_mem_pJ") / 1e6, "ann_energy_ops_uJ": mean("ann_energy_ops_pJ") / 1e6,
                 "ann_mac": mean("ann_mac"), "ann_mac_parameter_free": mean("ann_mac_parameter_free"),
                 "nonzero_input_ops": mean("nonzero_input_ops")}
    json.dump({"twin": {"checkpoint": a.ckpt, "miou": acc["miou"], "iou": acc["iou"]}, "tf32": False,
               "twin_energy_split_structure": te,
               "twin_nonzero_input_fraction_of_macs": te["fp32"]["nonzero_input_ops"] / te["fp32"]["ann_mac"],
               "minutes": (time.time() - t0) / 60, "created": time.strftime("%Y-%m-%d %H:%M:%S")},
              open(a.out, "w"), indent=2)
    print(f"twin {a.ckpt}: mIoU {acc['miou']:.4f} dyn {acc['iou']['dynamic']:.3f}")
