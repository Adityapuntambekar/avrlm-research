"""Weight-reuse sensitivity: energy with memory when each fetched weight serves 1, 4, 16 or 64 ops
(weight_reads_per_op = 1, 1/4, 1/16, 1/64), applied equally to the SNN and the twin. No training.

    python scripts/a4_weight_reuse.py --snn kd=runs/a4kd_w05_t2_pointnet2_snn_s0/best.pt [rp=...] \
        --twin runs/a4quick_pointnet2_ann_s0/best.pt --T 1
Split (exact) structure for both; the 10 energy scans of results/a4/energy_compare.json; 32 and 8 bit.
Twin dense = all MACs; twin zero-skip = only its measured non-zero-input ops, with their weight reads
also scaled by the reuse factor; blend MACs unchanged. Writes results/a4/weight_reuse.json.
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
from scripts.a4_twin_compare import load  # noqa: E402

REUSE = (1.0, 1 / 4, 1 / 16, 1 / 64)
PREC = {"fp32": CONSTANTS, "int8": CONSTANTS_INT8}


def measure(model, ds, frames, dev, twin=False):
    """{(reuse, prec): mean energy with memory in uJ}; for the twin: dense and zero-skip."""
    acc = {}
    with torch.no_grad():
        for f in frames:
            x = ds[f][0].unsqueeze(0).to(dev)
            meter = EnergyMeter(model)
            model(x)
            for r in REUSE:
                for p, k in PREC.items():
                    t = meter.report(constants=k, weight_reads_per_op=r)["totals"]
                    if twin:
                        wr = k.get("E_WEIGHT_READ_pJ", k["E_SRAM32_pJ"]) * r
                        zs = t["nonzero_input_ops"] * (k["E_MAC_pJ"] + wr) + t["ann_mac_parameter_free"] * (k["E_MAC_pJ"] + k["E_SRAM32_pJ"])
                        acc.setdefault((r, p), []).append((t["ann_energy_mem_pJ"], zs))
                    else:
                        acc.setdefault((r, p), []).append((t["snn_energy_mem_pJ"],))
            meter.detach()
    return {key: [float(np.mean(col)) / 1e6 for col in zip(*v)] for key, v in acc.items()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--snn", nargs="+", required=True, help="name=checkpoint (multi-level, spike_levels 3)")
    ap.add_argument("--twin", required=True)
    ap.add_argument("--T", type=int, default=1)
    ap.add_argument("--spike-levels", type=int, default=3)
    a = ap.parse_args()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = yaml.safe_load(open("configs/a4_pointnet2.yaml"))
    cfg["model"]["spike_levels"] = a.spike_levels
    dev = torch.device("cuda")
    t0 = time.time()
    ds = TorchFrames(KittiFormatDataset(cfg["data"]["root"], cfg["data"]["config"], split="test",
                                        num_points=cfg["data"]["num_points"], seed=cfg["seed"] + 2))
    frames = json.load(open("results/a4/energy_compare.json"))["test_frames_used"]
    tw = measure(split_spiking_inputs(copy.deepcopy(load(cfg, "pointnet2_ann", a.twin, dev))).eval(), ds, frames, dev, twin=True)
    rows = []
    for spec in a.snn:
        name, ckpt = spec.split("=", 1)
        m = split_spiking_inputs(copy.deepcopy(load(cfg, "pointnet2_snn", ckpt, dev))).eval()
        m.infer_T = a.T
        se = measure(m, ds, frames, dev)
        for (r, p), (e,) in sorted(se.items(), key=lambda kv: (-kv[0][0], kv[0][1])):
            dense, zs = tw[(r, p)]
            rows.append({"snn": name, "checkpoint": ckpt, "T": a.T, "weight_reads_per_op": r, "precision": p,
                         "snn_uJ": e, "twin_dense_uJ": dense, "twin_zero_skip_uJ": zs,
                         "snn_over_twin_dense": e / dense, "snn_over_twin_zero_skip": e / zs})
            print(f"{name} reuse 1/{round(1 / r)} {p}: SNN/twin {e / dense:.3f}, SNN/zero-skip twin {e / zs:.3f}")
    json.dump({"twin": a.twin, "scans": frames, "rows": rows, "notes": [__doc__.strip()],
               "minutes": (time.time() - t0) / 60, "created": time.strftime("%Y-%m-%d %H:%M:%S")},
              open("results/a4/weight_reuse.json", "w"), indent=2)
