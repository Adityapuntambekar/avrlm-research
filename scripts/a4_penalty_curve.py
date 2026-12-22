"""Firing-penalty curve with a RELATIVE target (plan of 2026-12-22), chosen on validation only.

    python scripts/a4_penalty_curve.py
Each weight w in (0, 0.01, 0.02, 0.05): fine-tune runs/a4kd_w05_t2_pointnet2_snn_s0/best.pt for 6 quick
epochs with the same multi-level spikes and distillation (w 0.5, T 2, seed-0 twin), plus a per-layer
target of 20% fewer spikes than the layer's rate over the first 20 training batches
(train.rate_penalty_relative 0.2). w = 0 is the control: the same extra fine-tuning, no penalty.
All four are run (a curve). Selection rule, unchanged: the LARGEST w > 0 whose best val mIoU is >= the
unpenalised model's best val mIoU - 0.01 (results/a4kd_w05_t2/...s0.json). Writes
results/a4/penalty_curve.json with best val mIoU and the val firing rate (spikes per neuron per step,
at the validation T of the config) of the best epoch. Test scans are never used here.
"""
import json
import subprocess
import sys
import time

WEIGHTS = (0.0, 0.01, 0.02, 0.05)
BASE = "results/a4kd_w05_t2/a4kd_w05_t2_pointnet2_snn_s0.json"

if __name__ == "__main__":
    ref = json.load(open(BASE))["best_val_miou"]
    rows = []
    for w in WEIGHTS:
        tag = "a4rpr_w" + f"{w:.2f}".replace(".", "")
        cmd = [sys.executable, "scripts/run_a3.py", "--tag", tag, "--config", "configs/a4_pointnet2.yaml",
               "--models", "pointnet2_snn", "--seeds", "0", "--epochs", "6", "--frame-stride", "3", "--workers", "2",
               "--spike-levels", "3", "--init-from", "runs/a4kd_w05_t2_pointnet2_snn_s0/best.pt",
               "--distill-weight", "0.5", "--distill-temp", "2", "--distill-teacher", "runs/a4quick_pointnet2_ann_s0/best.pt",
               "--rate-penalty", str(w), "--rate-penalty-relative", "0.2"]
        print(time.strftime("%H:%M:%S"), "running", " ".join(cmd[1:]), flush=True)
        subprocess.run(cmd, check=True)
        r = json.load(open(f"results/{tag}/{tag}_pointnet2_snn_s0.json"))
        h = max(r["history"], key=lambda e: e["val_miou"])
        rows.append({"weight": w, "tag": tag, "best_val_miou": r["best_val_miou"], "best_epoch": h["epoch"],
                     "val_firing_rate_best_epoch": h.get("val_firing_rate"),
                     "train_firing_rate_best_epoch": h.get("train_firing_rate"),
                     "within_0.01": r["best_val_miou"] >= ref - 0.01,
                     "checkpoint": f"runs/{tag}_pointnet2_snn_s0/best.pt"})
        print(rows[-1], flush=True)
    ok = [x for x in rows if x["weight"] > 0 and x["within_0.01"]]
    chosen = max(ok, key=lambda x: x["weight"]) if ok else None
    json.dump({"rule": __doc__.strip(), "reference_best_val_miou": ref, "reference_file": BASE,
               "curve": rows, "chosen": chosen, "created": time.strftime("%Y-%m-%d %H:%M:%S")},
              open("results/a4/penalty_curve.json", "w"), indent=2)
    print("chosen:", chosen)
