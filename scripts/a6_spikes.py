"""A6.1b: spike-density foveation, 3 seeds, final SNN and 2-bit ANN (rules: PROGRESS 2026-12-23, A6.1b).

  python scripts/a6_spikes.py extract --split val     # GPU: per-point labels, confidence, spike counts
  python scripts/a6_spikes.py score --split val       # CPU: picks the spike source -> results/a6/spike_source_val.json
  python scripts/a6_spikes.py extract --split test
  python scripts/a6_spikes.py score --split test      # -> results/a6/foveation_spikes.json (needs the val choice)

T=1, full fp32, every 5th scan. Per-point spike count = mean over channels of a block's last LIF:
"fp" = last FP block (one value per point), "sa" = last SA block's pooled centroids, carried to the
points by the network's 3-NN inverse-distance rule. 2-bit ANN: the activation level 0..3 instead.
Test sampling is the evaluation's (cfg seed + 2, scans read in order), checked against runs/eval_*.npz.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from avrlm.data import KittiFormatDataset, read_scan  # noqa: E402
from avrlm.mapping.foveation import choose, evaluate_scan, parent_scores, summarise  # noqa: E402
from avrlm.models.pointnet2_snn import gather, three_nn_weights  # noqa: E402
from avrlm.train import TorchFrames  # noqa: E402
from scripts.a4_twin_compare import load  # noqa: E402

CFG = "configs/a4_pointnet2.yaml"
STEP = 5
SEEDS = (0, 1, 2)
MODELS = {f"snn_s{s}": ("pointnet2_snn", f"runs/a4kd_w05_t2_pointnet2_snn_s{s}/best.pt",
                        "runs/eval_kd.npz" if s == 0 else f"runs/eval_kd_s{s}.npz") for s in SEEDS}
MODELS.update({f"q2_s{s}": ("pointnet2_q2", f"runs/a4q2_pointnet2_q2_s{s}/best.pt", f"runs/eval_q2_s{s}.npz")
               for s in SEEDS})
BUDGETS = {"val": (0.0, 0.1, 0.2, 1.0), "test": (0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 1.0)}
NPZ = "runs/a6_spikes_{}.npz"
CHOICE, OUT = "results/a6/spike_source_val.json", "results/a6/foveation_spikes.json"


def dataset(split):
    cfg = yaml.safe_load(open(CFG))
    cfg["model"]["spike_levels"] = 3
    return cfg, KittiFormatDataset(cfg["data"]["root"], cfg["data"]["config"], split=split,
                                   num_points=cfg["data"]["num_points"], seed=cfg["seed"] + 2)


class SpikeTap:
    """Records the last SA and FP blocks' outputs and the geometry of each forward."""

    def __init__(self, model):
        self.model, self.sa, self.fp, self.levels = model, None, None, None
        self.scale = [float(getattr(b.net[-1], "scale", 1.0)) for b in (model.sa[-1], model.fp[-1])]  # LSQAct step
        model.sa[-1].register_forward_hook(lambda _m, _i, o: setattr(self, "sa", o.amax(-1)))
        model.fp[-1].register_forward_hook(lambda _m, _i, o: setattr(self, "fp", o))
        geometry = model._geometry

        def tapped(xyz):
            out = geometry(xyz)
            self.levels = out[0]
            return out
        model._geometry = tapped

    def per_point(self):
        """(sa, fp): mean count per neuron, one value per input point (batch of one scan)."""
        xyz, cxyz = self.levels[0][0], self.levels[-1][2]
        c = (self.sa / self.scale[0]).mean(1, keepdim=True)                    # (1, 1, S)
        idx, w = three_nn_weights(xyz, cxyz, 2048)
        return (gather(c, idx) * w.unsqueeze(1)).sum(-1)[0, 0], (self.fp / self.scale[1]).mean(1)[0]


def extract(split):
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg, raw = dataset(split)
    ds = TorchFrames(raw)
    frames = list(range(0, len(raw), STEP))
    nets = {m: load(cfg, name, ck, "cuda") for m, (name, ck, _) in MODELS.items()}
    taps = {m: SpikeTap(net) for m, net in nets.items()}
    n = cfg["data"]["num_points"]
    index = np.zeros((len(frames), n), np.int32)
    labels = np.zeros((len(frames), n), np.uint8)
    out = {f"{m}|{k}": np.zeros((len(frames), n), np.uint8 if k == "pred" else np.float32)
           for m in nets for k in ("pred", "conf", "pdyn", "sa", "fp")}
    t0 = time.time()
    with torch.no_grad():
        for i in range(len(raw)):
            if split == "val" and i % STEP:
                continue                                   # test: read every scan, so the sampling matches
            it = raw[i]
            if i % STEP:
                continue
            j = i // STEP
            index[j], labels[j] = it["index"], it["labels"]
            raw_getitem, raw.__class__.__getitem__ = raw.__class__.__getitem__, lambda _s, _i, it=it: it
            try:
                x = ds[i][0].unsqueeze(0).cuda()           # same scaling as the evaluation, no second sampling
            finally:
                raw.__class__.__getitem__ = raw_getitem
            for m, net in nets.items():
                net.infer_T = 1
                prob = torch.softmax(net(x).sum(0), 1)[0]
                conf, pred = prob.max(0)
                sa, fp = taps[m].per_point()
                for k, v in (("pred", pred), ("conf", conf), ("pdyn", prob[2]), ("sa", sa), ("fp", fp)):
                    out[f"{m}|{k}"][j] = v.cpu().numpy()
            if j % 20 == 0:
                print(f"{split} scan {i}/{len(raw)} ({time.time() - t0:.0f}s)", flush=True)
    if split == "test":
        for m, (_, _, path) in MODELS.items():
            if path is None:                               # no saved evaluation of this model
                continue
            d = np.load(path)
            same = (d["label"].reshape(-1, n)[::STEP] == labels).mean()
            agree = (d["pred_T1"].reshape(-1, n)[::STEP] == out[f"{m}|pred"]).mean()
            print(f"{m}: labels identical {same:.6f}, predictions agree {agree:.6f}")
            if same != 1.0 or agree < 0.999:
                raise SystemExit("does not reproduce the saved evaluation; stop")
    np.savez_compressed(NPZ.format(split), frames=np.array(frames), index=index, label=labels, **out)
    print(f"saved {NPZ.format(split)} ({time.time() - t0:.0f}s)")


def gain(res, b):
    """G: fraction of the refine-all moving-object height gain recovered at budget b."""
    k = "height_mae_dynamic_m"
    return (res["0.0"][k] - res[str(b)][k]) / (res["0.0"][k] - res["1.0"][k])


def verdict(g):
    """Title rule fixed in PROGRESS 2026-12-23. g[name][budget] = 3-seed mean G."""
    eps = 1e-9
    spike = all(g["spike_density"][b] >= g["semantic"][b] - 0.10 - eps
                and g["spike_density"][b] >= g["nearest"][b] + 0.10 - eps for b in ("0.1", "0.2"))
    if not spike:
        return "network-guided"
    q2 = all(g["q2_density"][b] >= g["spike_density"][b] - 0.05 - eps for b in ("0.1", "0.2"))
    return "activation-guided" if q2 else "spike-driven"


def score(split):
    cfg, raw = dataset(split)
    d = np.load(NPZ.format(split))
    d = {k: d[k] for k in d.files}
    if split == "val":
        models, sources = [m for m in MODELS if m.startswith("snn")], ("fp", "sa")
        policies = ["semantic", "nearest"]
    else:
        models, sources = list(MODELS), (json.load(open(CHOICE))["chosen"],)
        policies = ["semantic", "uncertainty", "nearest", "random", "oracle"]
    jobs = [(p, p, None) for p in policies] + [(f"spike_density_{s}", "spike_density", s) for s in sources]
    rows, rng, t0 = {}, np.random.default_rng(1234), time.time()
    for j, f in enumerate(d["frames"]):
        seq, fi = raw.items[f]
        pts, lab = raw.full_labels(f, read_scan(os.path.join(raw.root, seq), raw.names[seq][fi]))
        valid = lab != 255
        ref_xyz, ref_lab = pts[valid, :3].astype(np.float64), lab[valid]
        sxyz, gt = pts[d["index"][j], :3].astype(np.float64), lab[d["index"][j]]
        for m in models:
            pred, conf = d[f"{m}|pred"][j].astype(np.int64), d[f"{m}|conf"][j]
            _, sig_gt = parent_scores(sxyz, np.where(gt == 255, 0, gt), conf)
            done = {}
            for name, pol, src in jobs:
                uk, sig = parent_scores(sxyz, pred, conf, spikes=d[f"{m}|{src}"][j] if src else None)
                for b in BUDGETS[split]:
                    if b in (0.0, 1.0) and b in done:      # the same for every policy
                        r = done[b]
                    else:
                        r = evaluate_scan(ref_xyz, ref_lab, sxyz, pred,
                                          choose(uk, sig, pol, b, rng=rng, oracle_dyn=sig_gt["dyn"]))
                        done[b] = r
                    rows.setdefault((m, name, str(b)), []).append(r)
        if j % 20 == 0:
            print(f"{split} scored {j}/{len(d['frames'])} ({time.time() - t0:.0f}s)", flush=True)
    res = {}
    for (m, name, b), v in rows.items():
        res.setdefault(m, {}).setdefault(name, {})[b] = summarise(v)
    g = {m: {n: {b: gain(r, b) for b in r if b not in ("0.0", "1.0")} for n, r in pol.items()} for m, pol in res.items()}

    def seeds(kind, name):
        return {b: {"mean": float(np.mean([g[f"{kind}_s{s}"][name][b] for s in SEEDS])),
                    "std": float(np.std([g[f"{kind}_s{s}"][name][b] for s in SEEDS], ddof=1))}
                for b in g[f"{kind}_s0"][name]}
    names = [n for n, _, _ in jobs]
    summ = {k: {n: seeds(k, n) for n in names} for k in ("snn", "q2") if f"{k}_s0" in g}
    out = {"split": split, "frames": [int(f) for f in d["frames"]], "metric": "G = fraction of the refine-all "
           "moving-object height gain recovered (height_mae_dynamic_m)", "G_3seed": summ, "G_per_seed": g, "results": res,
           "models": MODELS, "notes": [__doc__.strip()], "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    os.makedirs("results/a6", exist_ok=True)
    if split == "val":
        s = {src: float(np.mean([summ["snn"][f"spike_density_{src}"][b]["mean"] for b in ("0.1", "0.2")])) for src in sources}
        out.update(rule="higher mean of G(0.1) and G(0.2) over the 3 SNN seeds, validation only", source_score=s,
                   chosen=max(sources, key=lambda k: s[k]))
        json.dump(out, open(CHOICE, "w"), indent=2)
        print("source scores", s, "chosen", out["chosen"])
    else:
        sd = f"spike_density_{sources[0]}"
        mean = lambda k, n: {b: summ[k][n][b]["mean"] for b in ("0.1", "0.2")}
        gm = {"spike_density": mean("snn", sd), "semantic": mean("snn", "semantic"), "nearest": mean("snn", "nearest"),
              "q2_density": mean("q2", sd)}
        out.update(spike_source=sources[0], rule_inputs=gm, verdict=verdict(gm))
        json.dump(out, open(OUT, "w"), indent=2)
        print("verdict:", out["verdict"], json.dumps(gm))
    for k in summ:
        for n in names:
            print(f"{k:4s}{n:20s}", " ".join(f"{b}:{v['mean']:.3f}+-{v['std']:.3f}" for b, v in summ[k][n].items()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["extract", "score"])
    ap.add_argument("--split", choices=["val", "test"], required=True)
    a = ap.parse_args()
    {"extract": extract, "score": score}[a.cmd](a.split)
