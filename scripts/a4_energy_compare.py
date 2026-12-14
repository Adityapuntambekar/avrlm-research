"""Energy of PointNet2SNN before/after the exact rewrite (split_spiking_inputs), at T = 1/2/4, priced
at 32-bit (CONSTANTS) and 8-bit (CONSTANTS_INT8), against the ANN twin of the same structure.
Also checks on real scans that the rewrite does not change predictions. No training.

    python scripts/a4_energy_compare.py --ckpt runs/a4quick_pointnet2_snn_s0/best.pt
Writes results/a4/energy_compare.json.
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
from avrlm.train import TorchFrames, build_model  # noqa: E402

PRECISIONS = {"fp32": CONSTANTS, "int8": CONSTANTS_INT8}
KEYS = ("snn_mac", "snn_ac", "snn_mac_parameter_free", "snn_neuron_updates", "snn_weight_reads",
        "snn_membrane_accesses", "ann_mac", "ann_mac_parameter_free", "mean_firing_rate",
        "snn_energy_ops_pJ", "snn_energy_mem_pJ", "ann_energy_ops_pJ", "ann_energy_mem_pJ")


@torch.no_grad()
def forward_energy(model, x):
    meter = EnergyMeter(model)
    out = model(x)
    reps = {p: meter.report(constants=c)["totals"] for p, c in PRECISIONS.items()}
    meter.detach()
    return out, reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/a4_pointnet2.yaml")
    ap.add_argument("--ckpt", default="runs/a4quick_pointnet2_snn_s0/best.pt")
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--out", default="results/a4/energy_compare.json")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # full fp32: with TF32 (cuDNN default) rounding flips ~1-2% of spikes, so the two exact-equal
    # models would disagree on ~1% of points (measured 2026-12-14); TF32 off -> identical outputs.
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    orig = build_model(cfg).to(device)
    orig.load_state_dict(torch.load(a.ckpt, map_location=device, weights_only=True))
    orig.eval()
    split = split_spiking_inputs(copy.deepcopy(orig)).eval()
    ds = TorchFrames(KittiFormatDataset(cfg["data"]["root"], cfg["data"]["config"], split="test",
                                        num_points=cfg["data"]["num_points"], seed=cfg["seed"] + 2))
    frames = np.linspace(0, len(ds) - 1, a.frames).round().astype(int)
    acc = {}          # (variant, T, precision) -> list of totals
    agree, max_diff, t0 = [], 0.0, time.time()
    for f in frames:
        x = ds[int(f)][0].unsqueeze(0).to(device)
        for T in (1, 2, 4):
            outs = {}
            for name, m in (("original", orig), ("split", split)):
                m.infer_T = T
                outs[name], reps = forward_energy(m, x)
                for p, tot in reps.items():
                    acc.setdefault((name, T, p), []).append(tot)
            pa, pb = outs["original"].sum(0).argmax(1), outs["split"].sum(0).argmax(1)
            agree.append(float((pa == pb).float().mean()))
            max_diff = max(max_diff, float((outs["original"] - outs["split"]).abs().max()))
        print(f"frame {f} done ({time.time() - t0:.0f}s)", flush=True)

    rows = []
    for (name, T, p), tots in acc.items():
        e = {k: float(np.mean([t[k] for t in tots])) for k in KEYS}
        rows.append({"variant": name, "T": T, "precision": p, **e,
                     "snn_energy_mem_uJ": e["snn_energy_mem_pJ"] / 1e6, "ann_energy_mem_uJ": e["ann_energy_mem_pJ"] / 1e6,
                     "snn_over_ann_ops": e["snn_energy_ops_pJ"] / e["ann_energy_ops_pJ"],
                     "snn_over_ann_mem": e["snn_energy_mem_pJ"] / e["ann_energy_mem_pJ"]})
        print(f"{name:8s} T={T} {p}: SNN {rows[-1]['snn_energy_mem_uJ']:9.0f} uJ, twin {rows[-1]['ann_energy_mem_uJ']:9.0f} uJ "
              f"-> SNN/twin (with memory) {rows[-1]['snn_over_ann_mem']:.3f}, firing {e['mean_firing_rate']:.3f}")
    json.dump({
        "checkpoint": a.ckpt, "config": a.config, "test_frames_used": [int(f) for f in frames],
        "exactness_on_real_scans": {"tf32": False, "argmax_agreement_mean": float(np.mean(agree)),
                                    "argmax_agreement_min": float(np.min(agree)), "max_abs_logit_diff": max_diff},
        "notes": [
            "split = split_spiking_inputs: first conv of every block split into a spike part (accumulates, every "
            "timestep) and a time-invariant analog part (multiplied once per forward); decoder applies the conv to "
            "coarse-point spikes before the 3-NN blend (exact). Same checkpoint, no retraining.",
            "ann_* = ANN twin of the same structure (T=1, dense MACs). The twin of 'split' also uses the "
            "conv-before-blend order, which is exact for an ANN too, so the comparison stays like for like.",
            "3-NN blending is now counted (parameter-free MACs, per timestep for the SNN, once for the twin); "
            "earlier results (results/a4quick) did not count it.",
            "Not counted for either network: geometry (FPS, ball query, 3-NN search, distance matrices), "
            "activation reads, max-pooling over neighbours.",
            "int8 = CONSTANTS_INT8 in avrlm/energy.py (int8 weights/activations, int32 accumulators and membranes; "
            "neuron update priced as a 32-bit int multiply-add, conservative for the SNN).",
            "The checkpoint was trained with T=1; T=1 inference makes each spiking layer a binary-activation layer.",
        ],
        "rows": rows, "minutes": (time.time() - t0) / 60, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
