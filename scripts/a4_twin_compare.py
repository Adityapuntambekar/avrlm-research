"""Step 1 of the 2026-12-16 plan: trained ANN twin vs the SNN, full fp32, same 500 test scans and
sampled points as results/a4/tsweep_fp32.json (which holds the SNN at T=1 and T=4).

    python scripts/a4_twin_compare.py
- twin test mIoU / per-class IoU (all test scans, fixed seed, no workers, TF32 off)
- SNN at T=2 on the same scans (T=1/4 are in tsweep_fp32.json)
- twin energy on the 10 scans of results/a4/energy_compare.json, in the split structure (conv before
  blend; exact for the twin too, checked here), 32-bit and 8-bit, plus the fraction of its synaptic
  ops whose input is non-zero (what a zero-skipping accelerator would execute)
- split-SNN / twin energy ratios using the SNN rows of energy_compare.json
Writes results/a4/twin_compare.json.
"""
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
from avrlm.train import TorchFrames, build_model  # noqa: E402
from scripts.a4_tsweep import run_T  # noqa: E402

CFG, SNN_CKPT, ANN_CKPT = "configs/a4_pointnet2.yaml", "runs/a4quick_pointnet2_snn_s0/best.pt", "runs/a4quick_pointnet2_ann_s0/best.pt"


def load(cfg, name, ckpt, device):
    c = copy.deepcopy(cfg)
    c["model"]["name"] = name
    m = build_model(c).to(device)
    m.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    return m.eval()


if __name__ == "__main__":
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = yaml.safe_load(open(CFG))
    dev = torch.device("cuda")
    t0 = time.time()
    mk = lambda: TorchFrames(KittiFormatDataset(cfg["data"]["root"], cfg["data"]["config"], split="test",
                                                num_points=cfg["data"]["num_points"], seed=cfg["seed"] + 2))
    twin = load(cfg, "pointnet2_ann", ANN_CKPT, dev)
    snn = load(cfg, "pointnet2_snn", SNN_CKPT, dev)
    twin_acc = run_T(twin, mk(), 1, dev, 50)
    print(f"twin mIoU {twin_acc['miou']:.4f} {twin_acc['iou']} ({time.time() - t0:.0f}s)", flush=True)
    snn_T2 = run_T(snn, mk(), 2, dev, 50)
    print(f"SNN T=2 mIoU {snn_T2['miou']:.4f} {snn_T2['iou']} ({time.time() - t0:.0f}s)", flush=True)

    ec = json.load(open("results/a4/energy_compare.json"))
    frames = ec["test_frames_used"]
    twin_split = split_spiking_inputs(copy.deepcopy(twin)).eval()
    ds = mk()
    tots, max_diff = {"fp32": [], "int8": []}, 0.0
    with torch.no_grad():
        for f in frames:
            x = ds[f][0].unsqueeze(0).to(dev)
            meter = EnergyMeter(twin_split)
            out = twin_split(x)
            for p, c in (("fp32", CONSTANTS), ("int8", CONSTANTS_INT8)):
                tots[p].append(meter.report(constants=c)["totals"])
            meter.detach()
            max_diff = max(max_diff, float((out - twin(x)).abs().max()))
    twin_e = {}
    for p, ts in tots.items():
        mean = lambda k: float(np.mean([t[k] for t in ts]))
        twin_e[p] = {"ann_energy_mem_uJ": mean("ann_energy_mem_pJ") / 1e6, "ann_energy_ops_uJ": mean("ann_energy_ops_pJ") / 1e6,
                     "ann_mac": mean("ann_mac"), "ann_mac_parameter_free": mean("ann_mac_parameter_free"),
                     "nonzero_input_ops": mean("nonzero_input_ops")}
    nz_frac = twin_e["fp32"]["nonzero_input_ops"] / twin_e["fp32"]["ann_mac"]
    ratios = []
    for r in ec["rows"]:
        if r["variant"] == "split":
            ratios.append({"T": r["T"], "precision": r["precision"], "split_snn_energy_mem_uJ": r["snn_energy_mem_uJ"],
                           "trained_twin_energy_mem_uJ": twin_e[r["precision"]]["ann_energy_mem_uJ"],
                           "snn_over_twin_mem": r["snn_energy_mem_uJ"] / twin_e[r["precision"]]["ann_energy_mem_uJ"]})
    fp = json.load(open("results/a4/tsweep_fp32.json"))
    snn_rows = {r["T"]: {"miou": r["miou"], "iou": r["iou"]} for r in fp["rows"]}
    snn_rows[2] = {"miou": snn_T2["miou"], "iou": snn_T2["iou"]}
    out = {
        "what": "trained ANN twin vs SNN (quick settings: seed 0, 6 epochs, frame stride 3, N 16384, batch 4)",
        "tf32": False, "test_frames": len(ds),
        "twin": {"checkpoint": ANN_CKPT, "miou": twin_acc["miou"], "iou": twin_acc["iou"]},
        "snn": {"checkpoint": SNN_CKPT, "by_T": {str(k): snn_rows[k] for k in sorted(snn_rows)},
                "source": "T=1,4 from results/a4/tsweep_fp32.json; T=2 measured here (same scans, same sampling)"},
        "twin_energy_split_structure": twin_e, "twin_split_exact_max_abs_diff": max_diff,
        "twin_nonzero_input_fraction_of_macs": nz_frac,
        "split_snn_over_trained_twin": ratios,
        "notes": ["Twin energy counts are structural (dense MACs) and do not depend on its weights, except "
                  "nonzero_input_ops, which uses the trained twin's real ReLU outputs on the 10 scans.",
                  "SNN energy: split SNN rows of results/a4/energy_compare.json (same 10 scans).",
                  "Twin was trained with bf16 autocast (as A3); evaluated here in full fp32."],
        "minutes": (time.time() - t0) / 60, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    json.dump(out, open("results/a4/twin_compare.json", "w"), indent=2)
    print(json.dumps({k: out[k] for k in ("twin", "twin_nonzero_input_fraction_of_macs", "twin_split_exact_max_abs_diff")}, indent=1))
    for r in ratios:
        print(r)
