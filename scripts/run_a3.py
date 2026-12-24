"""SNN vs ANN twin, 3 seeds each, then results/<tag>/summary.json (mean +- std).

    python scripts/run_a3.py                       # A3: PointwiseSNN vs twin (6 trainings)
    python scripts/run_a3.py --smoke               # 20 frames, 1 epoch, 1 seed: checks the setup
    python scripts/run_a3.py --tag a4 --config configs/a4_pointnet2.yaml --models pointnet2_snn pointnet2_ann
Each run writes results/<tag>/<run>.json; a log goes to runs/<tag>_log.txt. Re-running skips finished runs.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from avrlm.train import CLASSES, load_cfg, run  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/a3_pointwise.yaml")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--tag", default="a3")
    ap.add_argument("--models", nargs="+", default=["pointwise_snn", "pointwise_ann"])
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--num-points", type=int)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--frame-stride", type=int, help="train on every k-th scan (quick runs)")
    ap.add_argument("--rate-penalty", type=float, help="firing-rate penalty weight (train.rate_penalty_weight)")
    ap.add_argument("--rate-penalty-relative", type=float,
                    help="per-layer target = (1 - this) x the layer's starting rate (train.rate_penalty_relative)")
    ap.add_argument("--init-from", help="checkpoint to start from (train.init_from), e.g. the trained twin")
    ap.add_argument("--spike-levels", type=int, help="max spikes per neuron per timestep (model.spike_levels)")
    ap.add_argument("--distill-weight", type=float, help="weight of the distillation loss (train.distill_weight)")
    ap.add_argument("--distill-temp", type=float, help="distillation temperature (train.distill_temperature)")
    ap.add_argument("--distill-teacher", help="teacher checkpoint (train.distill_teacher), an ANN twin")
    ap.add_argument("--spike-attention", type=float, help="A7.2: weight of the spike attention loss")
    a = ap.parse_args()
    out_dir = f"results/{a.tag}_smoke" if a.smoke else f"results/{a.tag}"
    os.makedirs("runs", exist_ok=True)
    logf = open(os.path.join("runs", f"{a.tag}_smoke_log.txt" if a.smoke else f"{a.tag}_log.txt"), "a")

    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    seeds = [0] if a.smoke else a.seeds
    results = {}
    for model in a.models:
        for seed in seeds:
            cfg = load_cfg(a.config, **{"model.name": model, "seed": seed, "data.num_workers": a.workers,
                                        "train.batch_size": a.batch_size, "data.num_points": a.num_points,
                                        "train.epochs": a.epochs, "data.train_frame_stride": a.frame_stride,
                                        "train.rate_penalty_weight": a.rate_penalty,
                                        "train.rate_penalty_relative": a.rate_penalty_relative,
                                        "train.init_from": a.init_from, "model.spike_levels": a.spike_levels,
                                        "train.distill_weight": a.distill_weight,
                                        "train.distill_temperature": a.distill_temp,
                                        "train.distill_teacher": a.distill_teacher,
                                        "train.spike_attention_weight": a.spike_attention})
            if a.smoke:
                cfg["data"]["limit_frames"], cfg["train"]["epochs"] = 20, 1
            cfg["run_name"] = f"{a.tag}_{model}_s{seed}"
            path = os.path.join(out_dir, cfg["run_name"] + ".json")
            if os.path.exists(path):
                log(f"skip {cfg['run_name']} (done)")
                results.setdefault(model, []).append(json.load(open(path)))
                continue
            results.setdefault(model, []).append(run(cfg, out_dir=out_dir, log=log))

    summary = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "smoke": a.smoke, "models": {}}
    for model, rs in results.items():
        m = np.array([r["test"]["miou"] for r in rs])
        per = {c: [r["test"]["iou"][c] for r in rs] for c in CLASSES}
        e = rs[0]["energy_per_frame"]
        summary["models"][model] = {
            "runs": [r["run"] for r in rs], "test_miou_mean": float(m.mean()), "test_miou_std": float(m.std(ddof=1)) if len(m) > 1 else 0.0,
            "test_iou_mean": {c: float(np.mean([v for v in per[c] if v is not None])) for c in CLASSES},
            "latency_ms_mean": float(np.mean([r["latency_ms_per_frame"] for r in rs])),
            "energy_uJ_per_frame_ops": (e["snn_energy_ops_pJ"] if model.endswith("snn") else e["ann_energy_ops_pJ"]) / 1e6,
            "energy_uJ_per_frame_with_mem": (e["snn_energy_mem_pJ"] if model.endswith("snn") else e["ann_energy_mem_pJ"]) / 1e6,
            "mean_firing_rate": e.get("mean_firing_rate") if model.endswith("snn") else None,
        }
        log(f"{model}: test mIoU {m.mean():.4f} +- {summary['models'][model]['test_miou_std']:.4f} over {len(m)} seeds")
    json.dump(summary, open(os.path.join(out_dir, "summary.json"), "w"), indent=2)
    log(f"wrote {out_dir}/summary.json")
