"""Firing-rate penalty on the final SNN (seed 0), weight chosen on VALIDATION only.

    python scripts/a4_penalty_sweep.py
Each candidate: fine-tune runs/a4kd_w05_t2_pointnet2_snn_s0/best.pt for 6 quick epochs with the same
multi-level spikes and distillation (w 0.5, T 2, seed-0 twin) plus train.rate_penalty_weight = w
(target 0.125 spikes per neuron per step). Rule fixed in advance: keep the LARGEST w whose best val mIoU
is >= the unpenalised model's best val mIoU - 0.01; candidates run in increasing order and the sweep
stops at the first that fails. Writes results/a4/penalty_choice.json. Test scans are never used here.
"""
import json
import subprocess
import sys
import time

CANDIDATES = (0.05, 0.2, 0.5)
BASE = "results/a4kd_w05_t2/a4kd_w05_t2_pointnet2_snn_s0.json"

if __name__ == "__main__":
    ref = json.load(open(BASE))["best_val_miou"]
    rows, chosen = [], None
    for w in CANDIDATES:
        tag = f"a4rp_w{str(w).replace('.', '')}"
        cmd = [sys.executable, "scripts/run_a3.py", "--tag", tag, "--config", "configs/a4_pointnet2.yaml",
               "--models", "pointnet2_snn", "--seeds", "0", "--epochs", "6", "--frame-stride", "3", "--workers", "2",
               "--spike-levels", "3", "--init-from", "runs/a4kd_w05_t2_pointnet2_snn_s0/best.pt",
               "--distill-weight", "0.5", "--distill-temp", "2", "--distill-teacher", "runs/a4quick_pointnet2_ann_s0/best.pt",
               "--rate-penalty", str(w)]
        print(time.strftime("%H:%M:%S"), "running", " ".join(cmd[1:]), flush=True)
        subprocess.run(cmd, check=True)
        r = json.load(open(f"results/{tag}/{tag}_pointnet2_snn_s0.json"))
        ok = r["best_val_miou"] >= ref - 0.01
        rows.append({"weight": w, "tag": tag, "best_val_miou": r["best_val_miou"], "within_0.01": ok,
                     "train_firing_rate_last_epoch": r["history"][-1].get("train_firing_rate"),
                     "checkpoint": f"runs/{tag}_pointnet2_snn_s0/best.pt"})
        print(rows[-1], flush=True)
        if not ok:
            break
        chosen = rows[-1]
    json.dump({"rule": __doc__.strip(), "reference_best_val_miou": ref, "reference_file": BASE,
               "candidates": rows, "chosen": chosen, "created": time.strftime("%Y-%m-%d %H:%M:%S")},
              open("results/a4/penalty_choice.json", "w"), indent=2)
    print("chosen:", chosen)
