"""Energy by part, two membrane accountings, every weight-reuse level, 3 seeds (T=1). No training.

    python scripts/a4_energy_parts.py [--q2 q2_s0=runs/a4q2_pointnet2_q2_s0/best.pt:0 ...]
                                      [--snn-extra rp=runs/.../best.pt:0 ...]
For each seed k in 0, 1, 2: the final SNN (runs/a4kd_w05_t2_pointnet2_snn_s<k>/best.pt, 3 spike
levels) against the twin of the same seed (runs/a4quick_pointnet2_ann_s<k>/best.pt). Extra models are
name=checkpoint:seed (compared with that seed's twin). All in the split (exact) structure, on the 10
energy scans of results/a4/energy_compare.json, fp32 weights, TF32 off, 32-bit and 8-bit pricing.
- membrane "sram" (default, conservative): one 32-bit membrane read + write per neuron per step;
  membrane "register": at T=1 the membrane is reset every frame and used once, so no SRAM traffic.
- twin zero-skip = only its ops with a non-zero input (x MAC + weight read) + parameter-free blend.
- 2-bit ANN (--q2): priced like spike counts, a value c costs c accumulates and c weight reads
  (zero-skipping, as the meter counts it); "dense" = a weight read for every op, zero or not, with
  the same accumulates. No neurons, no membrane.
Writes results/a4/energy_parts.json.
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
MEM = {"sram": False, "register": True}


def measure(model, ds, frames, dev, kind):
    """{(prec, reuse, mem): {"total": uJ, "parts": {name: uJ}, ...}} averaged over frames."""
    acc = {}
    with torch.no_grad():
        for f in frames:
            x = ds[f][0].unsqueeze(0).to(dev)
            meter = EnergyMeter(model)
            model(x)
            for p, k in PREC.items():
                kk = dict(CONSTANTS, **k)
                for r in REUSE:
                    wr = kk.get("E_WEIGHT_READ_pJ", kk["E_SRAM32_pJ"]) * r
                    for mname, reg in MEM.items():
                        if kind == "twin" and reg:
                            continue
                        t = meter.report(constants=k, weight_reads_per_op=r, membrane_in_register=reg)["totals"]
                        if kind == "twin":
                            row = {"dense": t["ann_energy_mem_pJ"], "parts_dense": t["parts_pJ"]["ann"],
                                   "zero_skip": t["nonzero_input_ops"] * (kk["E_MAC_pJ"] + wr)
                                   + t["ann_mac_parameter_free"] * (kk["E_MAC_pJ"] + kk["E_SRAM32_pJ"])}
                        else:
                            row = {"total": t["snn_energy_mem_pJ"], "parts": t["parts_pJ"]["snn"],
                                   "firing": t["mean_firing_rate"]}
                            if kind == "q2":
                                row["dense"] = t["snn_energy_mem_pJ"] - wr * t["snn_weight_reads"] + wr * t["ann_mac"]
                        acc.setdefault((p, r, mname), []).append(row)
            meter.detach()

    def avg(rows):
        out = {}
        for key in rows[0]:
            if isinstance(rows[0][key], dict):
                out[key] = {kk: float(np.mean([r[key][kk] for r in rows])) / 1e6 for kk in rows[0][key]}
            elif rows[0][key] is None:
                out[key] = None
            else:
                out[key] = float(np.mean([r[key] for r in rows])) / (1e6 if key != "firing" else 1)
        return out
    return {key: avg(v) for key, v in acc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--q2", nargs="*", default=[], help="name=checkpoint:seed of a 2-bit ANN twin")
    ap.add_argument("--snn-extra", nargs="*", default=[], help="name=checkpoint:seed of another SNN (3 levels)")
    ap.add_argument("--out", default="results/a4/energy_parts.json")
    a = ap.parse_args()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = yaml.safe_load(open("configs/a4_pointnet2.yaml"))
    cfg["model"]["spike_levels"] = 3
    dev = torch.device("cuda")
    t0 = time.time()
    ds = TorchFrames(KittiFormatDataset(cfg["data"]["root"], cfg["data"]["config"], split="test",
                                        num_points=cfg["data"]["num_points"], seed=cfg["seed"] + 2))
    frames = json.load(open("results/a4/energy_compare.json"))["test_frames_used"]
    models = [(f"snn_s{s}", "snn", "pointnet2_snn", f"runs/a4kd_w05_t2_pointnet2_snn_s{s}/best.pt", s) for s in (0, 1, 2)]
    for spec, kind, mname in [(x, "snn", "pointnet2_snn") for x in a.snn_extra] + [(x, "q2", "pointnet2_q2") for x in a.q2]:
        name, rest = spec.split("=", 1)
        ckpt, seed = rest.rsplit(":", 1)
        models.append((name, kind, mname, ckpt, int(seed)))
    twins = {}
    for s in sorted({m[4] for m in models}):
        ck = f"runs/a4quick_pointnet2_ann_s{s}/best.pt"
        twins[s] = measure(split_spiking_inputs(copy.deepcopy(load(cfg, "pointnet2_ann", ck, dev))).eval(), ds, frames, dev, "twin")
        print(f"twin s{s} measured ({time.time() - t0:.0f}s)", flush=True)
    rows = []
    for name, kind, mname, ckpt, s in models:
        m = split_spiking_inputs(copy.deepcopy(load(cfg, mname, ckpt, dev))).eval()
        if kind == "snn":
            m.infer_T = 1
        res = measure(m, ds, frames, dev, kind)
        for (p, r, mem), v in sorted(res.items(), key=lambda kv: (kv[0][0], -kv[0][1], kv[0][2])):
            tw = twins[s][(p, r, "sram")]
            row = {"model": name, "kind": kind, "checkpoint": ckpt, "seed": s, "precision": p, "weight_reads_per_op": r,
                   "membrane": mem if kind == "snn" else None, "energy_uJ": v["total"], "parts_uJ": v["parts"],
                   "mean_firing_rate": v["firing"], "twin_dense_uJ": tw["dense"], "twin_zero_skip_uJ": tw["zero_skip"],
                   "twin_parts_dense_uJ": tw["parts_dense"],
                   "over_twin_dense": v["total"] / tw["dense"], "over_twin_zero_skip": v["total"] / tw["zero_skip"]}
            if kind == "q2":
                row["dense_energy_uJ"] = v["dense"]
                row["dense_over_twin_dense"] = v["dense"] / tw["dense"]
                row["dense_over_twin_zero_skip"] = v["dense"] / tw["zero_skip"]
            if kind == "q2" and mem == "register":
                continue                                  # no membrane: both accountings are the same
            rows.append(row)
        print(f"{name} measured ({time.time() - t0:.0f}s)", flush=True)
    summary = []
    for p in PREC:
        for r in REUSE:
            for mem in MEM:
                sel = [x for x in rows if x["kind"] == "snn" and x["model"].startswith("snn_s") and x["precision"] == p
                       and x["weight_reads_per_op"] == r and x["membrane"] == mem]
                if len(sel) == 3:
                    d = {"precision": p, "weight_reads_per_op": r, "membrane": mem, "seeds": [x["seed"] for x in sel]}
                    for key in ("over_twin_dense", "over_twin_zero_skip"):
                        v = [x[key] for x in sel]
                        d[key] = {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1))}
                    summary.append(d)
                    print(f"SNN 3 seeds {p} reuse 1/{round(1 / r)} membrane {mem}: /twin {d['over_twin_dense']['mean']:.3f}"
                          f"+-{d['over_twin_dense']['std']:.3f}, /zero-skip twin {d['over_twin_zero_skip']['mean']:.3f}"
                          f"+-{d['over_twin_zero_skip']['std']:.3f}")
    json.dump({"scans": frames, "rows": rows, "snn_3seed_summary": summary, "notes": [__doc__.strip()],
               "minutes": (time.time() - t0) / 60, "created": time.strftime("%Y-%m-%d %H:%M:%S")},
              open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
