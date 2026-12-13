"""A4 memory/speed check on the GPU: one training step and one T=4 inference per setting.

    python scripts/a4_memcheck.py
Prints peak GPU memory and time per step for N in (16384, 8192) and batch in (4, 2), for the SNN
(fp32, train_T=1) and its ANN twin (bf16). Writes results/a4/memcheck.json.
"""
import json
import os
import sys
import time

import torch
import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from avrlm.train import build_model, logits_of  # noqa: E402

if __name__ == "__main__":
    assert torch.cuda.is_available(), "needs the GPU"
    dev = torch.device("cuda")
    base = yaml.safe_load(open("configs/a4_pointnet2.yaml"))
    rows = []
    for name in ("pointnet2_snn", "pointnet2_ann"):
        for n in (16384, 8192):
            for b in (4, 2):
                cfg = json.loads(json.dumps(base))
                cfg["model"]["name"] = name
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                row = {"model": name, "num_points": n, "batch": b}
                m = opt = x = y = loss = None
                try:
                    m = build_model(cfg).to(dev)
                    opt = torch.optim.AdamW(m.parameters(), 1e-3)
                    amp = torch.bfloat16 if name.endswith("ann") else None
                    x = torch.rand(b, 4, n, device=dev) * 2 - 1
                    y = torch.randint(0, 3, (b, n), device=dev)
                    times = []
                    for _ in range(3):
                        torch.cuda.synchronize(); t = time.perf_counter()
                        m.train()
                        with torch.autocast("cuda", dtype=amp, enabled=amp is not None):
                            loss = torch.nn.functional.cross_entropy(logits_of(m, x).float(), y)
                        opt.zero_grad(); loss.backward(); opt.step()
                        torch.cuda.synchronize(); times.append(time.perf_counter() - t)
                    row["train_step_s"] = round(min(times), 3)
                    row["train_peak_GB"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
                    m.eval()
                    with torch.no_grad(), torch.autocast("cuda", dtype=amp, enabled=amp is not None):
                        torch.cuda.synchronize(); t = time.perf_counter()
                        logits_of(m, x[:1])
                        torch.cuda.synchronize()
                    row["infer_frame_s"] = round(time.perf_counter() - t, 3)
                    row["ok"] = True
                except torch.cuda.OutOfMemoryError:
                    row["ok"] = False
                    row["error"] = "out of memory"
                m = opt = x = y = loss = None
                rows.append(row)
                print(row, flush=True)
    os.makedirs("results/a4", exist_ok=True)
    json.dump({"gpu": torch.cuda.get_device_name(0),
               "total_GB": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2), "rows": rows},
              open("results/a4/memcheck.json", "w"), indent=2)
    print("wrote results/a4/memcheck.json")
