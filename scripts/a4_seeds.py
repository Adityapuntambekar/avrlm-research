"""3-seed summary at T=1 for the final SNN pipeline (init from twin -> multi-level -> distillation)
and the ANN twin, from saved results only.

    python scripts/a4_seeds.py   -> results/a4/seeds_T1.json
Seed 0: results/a4/eval_kd.json + results/a4/twin_compare.json; seeds 1, 2: results/a4/eval_kd_s<k>.json +
results/a4/twin_s<k>.json. Each SNN's energy ratios are against the twin of the SAME seed. Std = sample
std (ddof=1) over the 3 seeds. All full fp32, same 500 test scans and sampled points.
"""
import json

import numpy as np

SRC = {0: ("results/a4/eval_kd.json", "results/a4/twin_compare.json"),
       1: ("results/a4/eval_kd_s1.json", "results/a4/twin_s1.json"),
       2: ("results/a4/eval_kd_s2.json", "results/a4/twin_s2.json")}
RATIOS = [("vs_twin_fp32", "fp32", "snn_over_twin_dense"), ("vs_twin_int8", "int8", "snn_over_twin_dense"),
          ("vs_zero_skip_twin_fp32", "fp32", "snn_over_twin_zero_skip"),
          ("vs_zero_skip_twin_int8", "int8", "snn_over_twin_zero_skip")]

if __name__ == "__main__":
    per = []
    for s, (snn_f, twin_f) in SRC.items():
        e, t = json.load(open(snn_f)), json.load(open(twin_f))
        en = {(r["T"], r["precision"]): r for r in e["energy"]}
        row = {"seed": s, "snn_file": snn_f, "twin_file": twin_f,
               "snn_miou": e["accuracy"]["1"]["miou"], "snn_dynamic_iou": e["accuracy"]["1"]["iou"]["dynamic"],
               "twin_miou": t["twin"]["miou"], "twin_dynamic_iou": t["twin"]["iou"]["dynamic"],
               "spike_count_per_neuron": en[(1, "fp32")]["mean_firing_rate"]}
        for name, p, key in RATIOS:
            row[name] = en[(1, p)][key]
        per.append(row)
    keys = [k for k in per[0] if k not in ("seed", "snn_file", "twin_file")]
    summ = {k: {"mean": float(np.mean([r[k] for r in per])), "std": float(np.std([r[k] for r in per], ddof=1))} for k in keys}
    gap = [r["twin_miou"] - r["snn_miou"] for r in per]
    summ["twin_minus_snn_miou"] = {"mean": float(np.mean(gap)), "std": float(np.std(gap, ddof=1))}
    json.dump({"T": 1, "seeds": [0, 1, 2], "per_seed": per, "mean_std": summ,
               "notes": [__doc__.strip()]}, open("results/a4/seeds_T1.json", "w"), indent=2)
    for k, v in summ.items():
        print(f"{k:28s} {v['mean']:.3f} +- {v['std']:.3f}")
