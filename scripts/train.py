"""Train + evaluate one run.  python scripts/train.py --config configs/a3_pointwise.yaml [--model pointwise_ann --seed 1]"""
import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from avrlm.train import load_cfg, run  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/a3_pointwise.yaml")
    ap.add_argument("--model")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--limit-frames", type=int)
    ap.add_argument("--workers", type=int)
    ap.add_argument("--out", default="results/a3")
    a = ap.parse_args()
    cfg = load_cfg(a.config, **{"model.name": a.model, "seed": a.seed, "train.epochs": a.epochs,
                                "data.limit_frames": a.limit_frames, "data.num_workers": a.workers})
    cfg["run_name"] = f"a3_{cfg['model']['name']}_s{cfg['seed']}"
    run(cfg, out_dir=a.out)
