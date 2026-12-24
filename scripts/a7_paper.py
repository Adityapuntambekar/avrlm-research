"""A7: the three checks for the IJCNN 2027 paper. Rules: docs/v2/A7_PROTOCOL.md (fixed before any run).

  python scripts/a7_paper.py clearance --split val|test   # A7.1 CPU: free space around moving objects
  python scripts/a7_paper.py resolution --split val|test  # A7.0 CPU: could the tested layers point at a cell at all?
  python scripts/a7_paper.py teach                        # A7.2 GPU: seed 0, three weights, chosen on val
  python scripts/a7_paper.py teach-seeds                  # A7.2 GPU: only if `teach` says go
  python scripts/a7_paper.py teach-test                   # A7.2 GPU + CPU: the one test run
Uses the predictions saved by scripts/a6_spikes.py (runs/a6_spikes_<split>.npz). T=1, every 5th scan.
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import scripts.a6_spikes as a6  # noqa: E402
from avrlm.data import read_scan  # noqa: E402
from avrlm.mapping.clearance import evaluate_clearance, reference, summarise_clearance  # noqa: E402
from avrlm.mapping.foveation import choose, evaluate_scan, parent_scores, summarise  # noqa: E402

SEEDS, OUT = (0, 1, 2), "results/a7"
BUDGETS = (0.0, 0.05, 0.1, 0.2, 0.5, 1.0)
KEY = ("0.1", "0.2")
WEIGHTS = (0.1, 0.3, 1.0)
BASE = "results/a4kd_w05_t2/a4kd_w05_t2_pointnet2_snn_s0.json"
H, C = "height_mae_dynamic_m", "clearance_mae_m"


# ---------------------------------------------------------------- shared scoring
def score(split, npz, models, jobs, extra=None, clearance=True):
    """jobs: (name, policy, signal). signal: None, a key of the npz ('sa', 'fp') or a key of extra(...).
    Returns rows[(model, name, budget)] = [per-scan dicts], in scan order."""
    _, raw = a6.dataset(split)
    with np.load(npz) as z:
        d = {k: z[k] for k in z.files}
    rng, rows, t0 = np.random.default_rng(1234), {}, time.time()
    for j, f in enumerate(d["frames"]):
        seq, fi = raw.items[f]
        pts, lab = raw.full_labels(f, read_scan(os.path.join(raw.root, seq), raw.names[seq][fi]))
        ok = lab != 255
        rxyz, rlab = pts[ok, :3].astype(np.float64), lab[ok]
        sxyz, gt = pts[d["index"][j], :3].astype(np.float64), lab[d["index"][j]]
        gt = np.where(gt == 255, 0, gt)
        ref = reference(rxyz, rlab) if clearance else None
        sigs = extra(sxyz, gt) if extra else {}
        for m in models:
            pred, conf = d[f"{m}|pred"][j].astype(np.int64), d[f"{m}|conf"][j]
            oracle = parent_scores(sxyz, gt, conf)[1]["dyn"]
            shared = {}
            for name, pol, src in jobs:
                spk = None if src is None else sigs[src] if src in sigs else d[f"{m}|{src}"][j]
                uk, sig = parent_scores(sxyz, pred, conf, spikes=spk)
                for b in BUDGETS:
                    r = shared.get(b)
                    if r is None:
                        keys = choose(uk, sig, pol, b, rng=rng, oracle_dyn=oracle)
                        r = evaluate_scan(rxyz, rlab, sxyz, pred, keys)
                        if clearance:
                            r.update({f"c_{k}": v for k, v in evaluate_clearance(ref, sxyz, pred, keys).items()})
                        if b in (0.0, 1.0):                       # the same for every policy
                            shared[b] = r
                    rows.setdefault((m, name, str(b)), []).append(r)
        if j % 20 == 0:
            print(f"{split} {j}/{len(d['frames'])} ({time.time() - t0:.0f}s)", flush=True)
    return rows


def pool(rows):
    out = summarise([{k: v for k, v in r.items() if not k.startswith("c_")} for r in rows])
    if "c_probes" in rows[0]:
        out.update(summarise_clearance([{k[2:]: v for k, v in r.items() if k.startswith("c_")} for r in rows]))
    return out


def table(rows):
    """res[model][policy][budget] = pooled measures."""
    res = {}
    for (m, n, b), v in rows.items():
        res.setdefault(m, {}).setdefault(n, {})[b] = pool(v)
    return res


def share(r, b, key):
    """Share of the refine-all improvement recovered at budget b; None when refining does not help."""
    full = r["0.0"][key] - r["1.0"][key]
    return (r["0.0"][key] - r[b][key]) / full if full > 0 else None


def seed_stats(res, kind, seeds, fn):
    v = [fn(res[f"{kind}_s{s}"]) for s in seeds]
    if any(x is None for x in v):
        return {"mean": None, "std": None, "per_seed": v}
    return {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)) if len(v) > 1 else None, "per_seed": v}


def save(name, obj):
    os.makedirs(OUT, exist_ok=True)
    obj["created"] = time.strftime("%Y-%m-%d %H:%M:%S")
    json.dump(obj, open(f"{OUT}/{name}.json", "w"), indent=2)
    print(f"wrote {OUT}/{name}.json")


# ---------------------------------------------------------------- A7.1 free space
def block_ci(rows, kind, a, b, n=2000, block=10):
    """95% interval of clearance error (a) - (b), a and b = (policy, budget): blocks of 10 neighbouring
    scans are resampled together (neighbouring scans are alike); the seeds share the same scans."""
    def arr(pb):
        r = [rows[(f"{kind}_s{s}", *pb)] for s in SEEDS]
        return np.array([[[x["c_clear_abs"], x["c_probes"]] for x in q] for q in r], float)     # seed, scan, 2
    A, B = arr(a), arr(b)
    blocks = np.array_split(np.arange(A.shape[1]), max(1, A.shape[1] // block))
    g = np.random.default_rng(0)

    def diff(ix):
        f = lambda M: (M[:, ix, 0].sum(1) / np.maximum(M[:, ix, 1].sum(1), 1)).mean()
        return f(A) - f(B)
    boot = [diff(np.concatenate([blocks[k] for k in g.integers(0, len(blocks), len(blocks))])) for _ in range(n)]
    return {"diff_m": float(diff(np.arange(A.shape[1]))), "ci95_m": [float(q) for q in np.percentile(boot, [2.5, 97.5])]}


def clearance_verdict(gain_m, sem, near):
    """Fixed in A7_PROTOCOL.md: 5 cm = one fine cell."""
    if gain_m < 0.05 or sem is None:
        return "detail does not improve free space"
    return "supported" if sem >= 0.70 and sem >= near + 0.10 else "detail helps, our policy does not capture it"


def clearance(split):
    npz = a6.NPZ.format(split)
    kinds = ("snn",) if split == "val" else ("snn", "q2")
    src = json.load(open(a6.CHOICE))["chosen"]
    jobs = [(p, p, None) for p in ("semantic", "uncertainty", "nearest", "random", "oracle")] + [("spike_density", "spike_density", src)]
    rows = score(split, npz, [f"{k}_s{s}" for k in kinds for s in SEEDS], jobs)
    res = table(rows)
    out = {"split": split, "spike_source": src, "results": res, "summary": {}}
    for k in kinds:
        gain = seed_stats(res, k, SEEDS, lambda r: r["semantic"]["0.0"][C] - r["semantic"]["1.0"][C])
        sh = {n: {b: seed_stats(res, k, SEEDS, lambda r: share(r[n], b, C)) for b in ("0.05", *KEY, "0.5")} for n, _, _ in jobs}
        none = ("semantic", "0.0")
        out["summary"][k] = {
            "refine_all_gain_m": gain, "share_of_gain": sh,
            "ci": {"none - semantic@0.1": block_ci(rows, k, none, ("semantic", "0.1")),
                   "none - refine all": block_ci(rows, k, none, ("semantic", "1.0")),
                   "nearest@0.1 - semantic@0.1": block_ci(rows, k, ("nearest", "0.1"), ("semantic", "0.1")),
                   "random@0.1 - spike_density@0.1": block_ci(rows, k, ("random", "0.1"), ("spike_density", "0.1"))},
            "verdict": clearance_verdict(gain["mean"], sh["semantic"]["0.1"]["mean"], sh["nearest"]["0.1"]["mean"])}
        print(k, json.dumps(out["summary"][k]["ci"], indent=1), out["summary"][k]["verdict"])
    save(f"clearance_{split}", out)


# ---------------------------------------------------------------- A7.0 resolution of the tested layers
def perfect_signals(sxyz, gt):
    """What each encoder block would tell the map if it knew the truth: its own centroids, grouping and
    3-NN carry-over (as a6.SpikeTap does), with the true moving label in place of spikes.
    own = the centroid point is moving; group = any moving point in its receptive field (max-pool)."""
    import torch
    from avrlm.models.pointnet2_snn import ball_query, farthest_point_sample, gather, three_nn_weights
    x = torch.from_numpy((sxyz / 50.0).astype(np.float32))[None]
    flag = torch.from_numpy((gt == 2).astype(np.float32))[None, None]
    out, cur, own, grp = {}, x, flag, flag
    for lvl, (n, r) in enumerate(zip((4096, 1024, 256), (0.5, 1.0, 2.0)), 1):
        ci = farthest_point_sample(cur, min(n, cur.shape[1]))
        c = torch.gather(cur, 1, ci.unsqueeze(-1).expand(-1, -1, 3))
        grp = gather(grp, ball_query(cur, c, r / 50.0, 32)).amax(-1)
        own = gather(own, ci)
        idx, w = three_nn_weights(x, c)
        for k, v in (("own", own), ("group", grp)):
            out[f"sa{lvl}_{k}"] = (gather(v, idx) * w.unsqueeze(1)).sum(-1)[0, 0].numpy()
        cur = c
    out["points"] = (gt == 2).astype(np.float32)
    return out


def resolution(split):
    names = [f"sa{i}_{k}" for i in (1, 2, 3) for k in ("own", "group")] + ["points"]
    jobs = [("semantic", "semantic", None), ("nearest", "nearest", None)] + [(n, "spike_density", n) for n in names]
    res = table(score(split, a6.NPZ.format(split), [f"snn_s{s}" for s in SEEDS], jobs, extra=perfect_signals, clearance=False))
    g = {n: {b: seed_stats(res, "snn", SEEDS, lambda r: share(r[n], b, H)) for b in KEY} for n, _, _ in jobs}
    for n in g:
        print(f"{n:12s}", " ".join(f"{b}:{g[n][b]['mean']:.3f}" for b in KEY))
    save(f"resolution_{split}", {"split": split, "what": "G (height) when a block's centroids carry the TRUE moving label", "G_3seed": g})


# ---------------------------------------------------------------- A7.2 teaching spikes to attend
def taught_name(kind, w, s):
    return f"a7t_w{str(w).replace('.', '')}", f"pointnet2_{kind}", s


def train_taught(kind, w, s):
    tag, model, s = taught_name(kind, w, s)
    init = f"runs/a4kd_w05_t2_pointnet2_snn_s{s}/best.pt" if kind == "snn" else f"runs/a4q2_pointnet2_q2_s{s}/best.pt"
    subprocess.run([sys.executable, "scripts/run_a3.py", "--tag", tag, "--config", "configs/a4_pointnet2.yaml",
                    "--models", model, "--seeds", str(s), "--epochs", "6", "--frame-stride", "3", "--workers", "2",
                    "--spike-levels", "3", "--init-from", init, "--distill-weight", "0.5", "--distill-temp", "2",
                    "--distill-teacher", f"runs/a4quick_pointnet2_ann_s{s}/best.pt", "--spike-attention", str(w)], check=True)
    return json.load(open(f"results/{tag}/{tag}_{model}_s{s}.json"))


def extract_taught(split, models):
    a6.MODELS, a6.NPZ = {k: (f"pointnet2_{v[0]}", "runs/{}_{}_s{}/best.pt".format(*taught_name(*v)), None)
                         for k, v in models.items()}, "runs/a7_taught_{}.npz"
    a6.extract(split)
    return a6.NPZ.format(split)


JOBS = [("semantic", "semantic", None), ("nearest", "nearest", None), ("spike_density", "spike_density", "fp")]


def passes(g):
    """Same bar as the title rule: within 0.10 of semantic and 0.10 above nearest, at both budgets."""
    return all(g["spike_density"][b] >= g["semantic"][b] - 0.10 - 1e-9
               and g["spike_density"][b] >= g["nearest"][b] + 0.10 - 1e-9 for b in KEY)


def teach():
    ref = json.load(open(BASE))["best_val_miou"]
    miou = {w: train_taught("snn", w, 0)["best_val_miou"] for w in WEIGHTS}
    models = {f"w{w}_s0": ("snn", w, 0) for w in WEIGHTS}
    res = table(score("val", extract_taught("val", models), list(models), JOBS, clearance=False))
    curve = []
    for w in WEIGHTS:
        g = {n: {b: share(res[f"w{w}_s0"][n], b, H) for b in KEY} for n, _, _ in JOBS}
        curve.append({"weight": w, "best_val_miou": miou[w], "miou_ok": miou[w] >= ref - 0.01, "G": g,
                      "mean_G": float(np.mean(list(g["spike_density"].values()))),
                      "beats_nearest": all(g["spike_density"][b] >= g["nearest"][b] + 0.10 for b in KEY)})
    ok = [c for c in curve if c["miou_ok"] and c["beats_nearest"]]
    chosen = max(ok, key=lambda c: c["mean_G"])["weight"] if ok else None
    save("teach_val", {"reference_best_val_miou": ref, "curve": curve, "chosen_weight": chosen, "go": chosen is not None})
    print(json.dumps(curve, indent=1), "GO, weight" if ok else "STOP: report as a one-seed negative", chosen)


def chosen_weight():
    c = json.load(open(f"{OUT}/teach_val.json"))
    if not c["go"]:
        raise SystemExit("teach_val.json says stop")
    return c["chosen_weight"]


def teach_seeds():
    w = chosen_weight()
    for kind, seeds in (("snn", (1, 2)), ("q2", SEEDS)):
        for s in seeds:
            train_taught(kind, w, s)


def teach_test():
    if os.path.exists(f"{OUT}/teach_test.json"):
        raise SystemExit("the test run is done; it is run once")
    w = chosen_weight()
    models = {f"{k}_s{s}": (k, w, s) for k in ("snn", "q2") for s in SEEDS}
    res = table(score("test", extract_taught("test", models), list(models), JOBS))
    out = {"weight": w, "layer": "last FP block, one value per point", "results": res, "summary": {}}
    for k, before in (("snn", "a4kd_w05_t2"), ("q2", "a4q2")):
        g = {n: {b: seed_stats(res, k, SEEDS, lambda r: share(r[n], b, H)) for b in KEY} for n, _, _ in JOBS}
        load = lambda tag: [json.load(open(f"results/{tag}/{tag}_pointnet2_{k}_s{s}.json"))["test"] for s in SEEDS]
        new, old = load(taught_name(k, w, 0)[0]), load(before)
        out["summary"][k] = {
            "G_height": g, "G_clearance": {n: {b: seed_stats(res, k, SEEDS, lambda r: share(r[n], b, C)) for b in KEY} for n, _, _ in JOBS},
            "passes": passes({n: {b: g[n][b]["mean"] for b in KEY} for n in g}),
            "miou_change_per_seed": [a["miou"] - b["miou"] for a, b in zip(new, old)],
            "dynamic_iou_change_per_seed": [a["iou"]["dynamic"] - b["iou"]["dynamic"] for a, b in zip(new, old)]}
        print(k, json.dumps(out["summary"][k], indent=1))
    save("teach_test", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["clearance", "resolution", "teach", "teach-seeds", "teach-test"])
    ap.add_argument("--split", choices=["val", "test"], default="val")
    a = ap.parse_args()
    {"clearance": lambda: clearance(a.split), "resolution": lambda: resolution(a.split), "teach": teach,
     "teach-seeds": teach_seeds, "teach-test": teach_test}[a.cmd]()
