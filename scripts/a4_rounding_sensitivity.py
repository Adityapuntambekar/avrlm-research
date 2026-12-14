"""How much does float rounding move PointNet2SNN's predictions? Same checkpoint, same scans, three
GPU settings vs full fp32:
  conv_tf32 = PyTorch default (cuDNN convolutions in TF32, matmul fp32): rounding in the layers only;
  all_tf32  = convolutions AND matmuls in TF32: also changes torch.cdist, i.e. which neighbours
              ball query / 3-NN pick (geometry), not only the layer arithmetic.
Spikes are thresholded, so a tiny rounding change can flip a spike and cascade.

    python scripts/a4_rounding_sensitivity.py   -> results/a4/rounding_sensitivity.json
"""
import json
import os
import sys

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from avrlm.data import KittiFormatDataset  # noqa: E402
from avrlm.train import TorchFrames, build_model  # noqa: E402


def set_tf32(conv, matmul):
    torch.backends.cudnn.allow_tf32 = conv
    torch.backends.cuda.matmul.allow_tf32 = matmul


if __name__ == "__main__":
    cfg = yaml.safe_load(open("configs/a4_pointnet2.yaml"))
    dev = torch.device("cuda")
    m = build_model(cfg).to(dev)
    m.load_state_dict(torch.load("runs/a4quick_pointnet2_snn_s0/best.pt", map_location=dev, weights_only=True))
    m.eval()
    ds = TorchFrames(KittiFormatDataset(cfg["data"]["root"], cfg["data"]["config"], split="test",
                                        num_points=cfg["data"]["num_points"], seed=cfg["seed"] + 2))
    frames = [0, 125, 250, 375, 499]
    rows = []
    with torch.no_grad():
        for f in frames:
            x = ds[f][0].unsqueeze(0).to(dev)
            for T in (1, 4):
                m.infer_T = T
                set_tf32(False, False)
                ref = m(x)
                for name, conv, mm in (("conv_tf32", True, False), ("all_tf32", True, True)):
                    set_tf32(conv, mm)
                    a = m(x)
                    rows.append({"frame": f, "T": T, "setting": name,
                                 "argmax_changed_fraction": float((a.sum(0).argmax(1) != ref.sum(0).argmax(1)).float().mean()),
                                 "max_abs_logit_diff": float((a - ref).abs().max())})
    summary = {f"{s}_T{T}": float(np.mean([r["argmax_changed_fraction"] for r in rows if r["T"] == T and r["setting"] == s]))
               for s in ("conv_tf32", "all_tf32") for T in (1, 4)}
    json.dump({"what": "PointNet2SNN argmax changes vs full fp32 (same weights, same input)",
               "checkpoint": "runs/a4quick_pointnet2_snn_s0/best.pt", "frames": frames,
               "mean_argmax_changed_fraction": summary, "rows": rows}, open("results/a4/rounding_sensitivity.json", "w"), indent=2)
    print(summary)
