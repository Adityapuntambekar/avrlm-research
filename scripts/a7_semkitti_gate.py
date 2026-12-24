"""A7 step 3a gate (dated note 2026-12-24): SNN seed 0, SemanticKITTI val dynamic IoU at T=1, threshold 0.15.

  python scripts/a7_semkitti_gate.py   # GPU -> results/a7/semkitti_gate.json. Validation only, no test scan is read.
"""
import json
import os
import sys
import time

import torch
import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from avrlm.data import KittiFormatDataset  # noqa: E402
from avrlm.train import CLASSES, TorchFrames, evaluate  # noqa: E402
from scripts.a4_twin_compare import load  # noqa: E402

CFG, GATE = "configs/a7k_pointnet2.yaml", 0.15
NETS = {"snn": ("pointnet2_snn", "runs/a7k_kd_pointnet2_snn_s0/best.pt"),      # the gate
        "ann": ("pointnet2_ann", "runs/a7k_ann_pointnet2_ann_s0/best.pt"),     # for context only
        "q2": ("pointnet2_q2", "runs/a7k_q2_pointnet2_q2_s0/best.pt")}


def main():
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    out = {}
    for k, (name, ck) in NETS.items():
        cfg = yaml.safe_load(open(CFG))
        cfg["model"]["spike_levels"] = 3
        d = cfg["data"]
        ds = KittiFormatDataset(d["root"], d["config"], split="val", num_points=d["num_points"], seed=cfg["seed"] + 2)
        net = load(cfg, name, ck, "cuda")
        net.infer_T = 1
        _, iou, miou = evaluate(net, torch.utils.data.DataLoader(TorchFrames(ds), batch_size=1), torch.device("cuda"))
        out[k] = {"miou": float(miou), "iou": dict(zip(CLASSES, map(float, iou))), "scans": len(ds)}
        print(k, out[k], flush=True)
    dyn = out["snn"]["iou"]["dynamic"]
    res = {"rule": f"SNN seed 0, val dynamic IoU at T=1 >= {GATE}", "dynamic_iou": dyn, "passed": dyn >= GATE, "nets_T1": out,
           "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    json.dump(res, open("results/a7/semkitti_gate.json", "w"), indent=2)
    print("GATE", "passed" if res["passed"] else "failed", round(dyn, 4))


if __name__ == "__main__":
    main()
