"""Evaluate one trained PointNet2SNN variant for the 2026-12-16 table (no training).

    python scripts/a4_eval_variant.py --name ift --ckpt runs/a4ift_pointnet2_snn_s0/best.pt [--spike-levels 3]

Full fp32 (TF32 off). Same 500 test scans and sampled points as results/a4/twin_compare.json.
- accuracy at T=1/2/4: mIoU, per-class IoU
- per-point confidence (max softmax of the SNN logits): per-point arrays (conf, pred, label) saved to
  runs/eval_<name>.npz for the cascade (not committed: large); summary in the JSON: accuracy and
  dynamic recall/precision above confidence thresholds, and accuracy by confidence decile
- energy of the split (exact) model on the 10 scans of results/a4/energy_compare.json, 32-bit and
  8-bit, and the ratio to the twin (dense, and zero-skipping: only ops with a non-zero input, using
  the trained twin's measured counts in results/a4/twin_compare.json)
Writes results/a4/eval_<name>.json.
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
from avrlm.train import CLASSES, IGNORE, TorchFrames, build_model, confusion, iou_from_conf  # noqa: E402

PREC = {"fp32": CONSTANTS, "int8": CONSTANTS_INT8}
TS = (1, 2, 4)
THRESH = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)


def twin_energy(path="results/a4/twin_compare.json"):
    """Dense and zero-skipping twin energy with memory (uJ) from a twin_compare-style JSON."""
    e = json.load(open(path))["twin_energy_split_structure"]
    out = {}
    for p, k in PREC.items():
        t, wr = e[p], k.get("E_WEIGHT_READ_pJ", k["E_SRAM32_pJ"])
        zs = t["nonzero_input_ops"] * (k["E_MAC_pJ"] + wr) + t["ann_mac_parameter_free"] * (k["E_MAC_pJ"] + k["E_SRAM32_pJ"])
        out[p] = {"dense_uJ": t["ann_energy_mem_uJ"], "zero_skip_uJ": zs / 1e6}
    return out


def conf_summary(conf, pred, lab):
    m = lab != IGNORE
    conf, pred, lab = conf[m], pred[m], lab[m]
    ok = pred == lab
    rows = []
    for th in THRESH:
        s = conf >= th
        dyn_true, dyn_pred = lab == 2, pred == 2
        rows.append({"threshold": th, "coverage": float(s.mean()), "accuracy": float(ok[s].mean()) if s.any() else None,
                     "accuracy_below": float(ok[~s].mean()) if (~s).any() else None,
                     "dynamic_points_covered": float((s & dyn_true).sum() / max(dyn_true.sum(), 1)),
                     "dynamic_precision_covered": float((s & dyn_true & dyn_pred).sum() / max((s & dyn_pred).sum(), 1))})
    edges = np.quantile(conf, np.linspace(0, 1, 11))
    dec = [{"conf_from": float(edges[i]), "conf_to": float(edges[i + 1]),
            "accuracy": float(ok[(conf >= edges[i]) & (conf <= edges[i + 1])].mean())} for i in range(10)]
    return {"labelled_points": int(m.sum()), "mean_conf": float(conf.mean()), "by_threshold": rows, "by_decile": dec}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--spike-levels", type=int, default=1)
    ap.add_argument("--model", default="pointnet2_snn", help="pointnet2_snn, or pointnet2_q2 (2-bit ANN twin; use --ts 1)")
    ap.add_argument("--config", default="configs/a4_pointnet2.yaml")
    ap.add_argument("--ts", type=int, nargs="+", default=list(TS), help="timesteps to evaluate")
    ap.add_argument("--twin-file", default="results/a4/twin_compare.json", help="twin energy counts (same seed)")
    a = ap.parse_args()
    ts_run = tuple(a.ts)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = yaml.safe_load(open(a.config))
    cfg["model"]["spike_levels"] = a.spike_levels
    cfg["model"]["name"] = a.model
    dev = torch.device("cuda")
    model = build_model(cfg).to(dev)
    model.load_state_dict(torch.load(a.ckpt, map_location=dev, weights_only=True))
    model.eval()
    ds = TorchFrames(KittiFormatDataset(cfg["data"]["root"], cfg["data"]["config"], split="test",
                                        num_points=cfg["data"]["num_points"], seed=cfg["seed"] + 2))
    t0 = time.time()
    cms = {T: np.zeros((3, 3), np.int64) for T in ts_run}
    store = {T: {"conf": [], "pred": []} for T in ts_run}
    labels = []
    with torch.no_grad():
        for i in range(len(ds)):
            x, y = ds[i]
            x = x.unsqueeze(0).to(dev)
            lab = y.numpy()
            labels.append(lab.astype(np.uint8))
            for T in ts_run:
                model.infer_T = T
                p = torch.softmax(model(x).sum(0), 1)[0]          # (C, N)
                conf, pred = p.max(0)
                pred = pred.cpu().numpy()
                cms[T] += confusion(pred, lab)
                store[T]["conf"].append(conf.cpu().numpy().astype(np.float16))
                store[T]["pred"].append(pred.astype(np.uint8))
            if i % 100 == 0:
                print(f"scan {i}/{len(ds)} ({time.time() - t0:.0f}s)", flush=True)
    lab_all = np.concatenate(labels).astype(np.int64)
    acc, conf_js = {}, {}
    for T in ts_run:
        iou, miou = iou_from_conf(cms[T])
        acc[str(T)] = {"miou": miou, "iou": dict(zip(CLASSES, [None if np.isnan(v) else float(v) for v in iou]))}
        c, pr = np.concatenate(store[T]["conf"]).astype(np.float32), np.concatenate(store[T]["pred"]).astype(np.int64)
        conf_js[str(T)] = conf_summary(c, pr, lab_all)
    np.savez_compressed(f"runs/eval_{a.name}.npz", label=np.concatenate(labels),
                        **{f"conf_T{T}": np.concatenate(store[T]["conf"]) for T in ts_run},
                        **{f"pred_T{T}": np.concatenate(store[T]["pred"]) for T in ts_run})
    print(f"accuracy done ({time.time() - t0:.0f}s): " + ", ".join(f"T={T} {acc[str(T)]['miou']:.4f}/{acc[str(T)]['iou']['dynamic']:.3f}" for T in ts_run), flush=True)

    split = split_spiking_inputs(copy.deepcopy(model)).eval()
    frames = json.load(open("results/a4/energy_compare.json"))["test_frames_used"]
    tw = twin_energy(a.twin_file)
    tots = {}
    with torch.no_grad():
        for f in frames:
            x = ds[f][0].unsqueeze(0).to(dev)
            for T in ts_run:
                split.infer_T = T
                meter = EnergyMeter(split)
                split(x)
                for p, k in PREC.items():
                    tots.setdefault((T, p), []).append(meter.report(constants=k)["totals"])
                meter.detach()
    energy = []
    for (T, p), ts in sorted(tots.items()):
        e = float(np.mean([t["snn_energy_mem_pJ"] for t in ts])) / 1e6
        energy.append({"T": T, "precision": p, "snn_energy_mem_uJ": e,
                       "snn_energy_ops_uJ": float(np.mean([t["snn_energy_ops_pJ"] for t in ts])) / 1e6,
                       "mean_firing_rate": (float(np.mean([t["mean_firing_rate"] for t in ts]))
                                            if ts[0]["mean_firing_rate"] is not None else None),
                       "snn_ac": float(np.mean([t["snn_ac"] for t in ts])),
                       "snn_over_twin_dense": e / tw[p]["dense_uJ"], "snn_over_twin_zero_skip": e / tw[p]["zero_skip_uJ"]})
    out = {"name": a.name, "model": a.model, "checkpoint": a.ckpt, "spike_levels": a.spike_levels, "tf32": False, "twin_file": a.twin_file,
           "test_frames": len(ds), "accuracy": acc, "confidence": conf_js, "energy": energy, "twin_energy_uJ": tw,
           "per_point_file": f"runs/eval_{a.name}.npz (not committed)",
           "notes": ["mean_firing_rate = mean spike count per neuron per timestep (can exceed 1 with multi-level spikes)",
                     "multi-level: a spike count of c is counted as c accumulates (and c weight reads)",
                     "twin zero-skip energy: trained twin's non-zero-input ops x (MAC + weight read) + blend, "
                     "from results/a4/twin_compare.json counts"],
           "minutes": (time.time() - t0) / 60, "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    json.dump(out, open(f"results/a4/eval_{a.name}.json", "w"), indent=2)
    for r in energy:
        print(f"T={r['T']} {r['precision']}: SNN {r['snn_energy_mem_uJ']:.0f} uJ, /twin {r['snn_over_twin_dense']:.3f}, "
              f"/zero-skip twin {r['snn_over_twin_zero_skip']:.3f}, firing {r['mean_firing_rate']}")


if __name__ == "__main__":
    main()
