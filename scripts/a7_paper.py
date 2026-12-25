"""A7: the three checks for the IJCNN 2027 paper. Rules: docs/v2/A7_PROTOCOL.md (fixed before any run).

  python scripts/a7_paper.py clearance --split val|test   # A7.1 CPU: free space around moving objects
  python scripts/a7_paper.py resolution --split val|test  # A7.0 CPU: could the tested layers point at a cell at all?
  python scripts/a7_paper.py truelabel --split val|test   # A7.1 CPU: the same map with TRUE labels on the sampled points
  python scripts/a7_paper.py blocks                       # A7.3 GPU + CPU, val only: spike density of all six blocks
  python scripts/a7_paper.py blocks-test                  # A7.3 GPU + CPU: the block chosen by `blocks`, once on test
  python scripts/a7_paper.py controls --split val|test    # step 1 CPU: rank cells by height, height range, points, intensity
  python scripts/a7_paper.py memory --split val|test      # section A CPU: every policy at the same number of FINE cells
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
from avrlm.mapping.foveation import choose, choose_fine, evaluate_scan, fine_cost, parent_scores, ranking, summarise  # noqa: E402

SEEDS, OUT = (0, 1, 2), "results/a7"
BUDGETS = (0.0, 0.05, 0.1, 0.2, 0.5, 1.0)
FINE_BUDGETS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0)     # share of the near fine cells (dated note, 25 December)
KEY = ("0.1", "0.2")
WEIGHTS = (0.1, 0.3, 1.0)
BASE = "results/a4kd_w05_t2/a4kd_w05_t2_pointnet2_snn_s0.json"
H, C = "height_mae_dynamic_m", "clearance_mae_m"


# ---------------------------------------------------------------- shared scoring
def score(split, npz, models, jobs, extra=None, clearance=True, fine=False):
    """jobs: (name, policy, signal). signal: None, a key of the npz ('sa', 'fp') or a key of extra(...).
    fine: False = budgets in coarse cells (24 December and before); True = equal memory (choose_fine).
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
        sigs = extra(sxyz, gt, pts[d["index"][j], 3]) if extra else {}
        for m in models:
            pred, conf = d[f"{m}|pred"][j].astype(np.int64), d[f"{m}|conf"][j]
            oracle = parent_scores(sxyz, gt, conf)[1]["dyn"]
            shared = {}
            for name, pol, src in jobs:
                spk = None if src is None else sigs[src] if src in sigs else d[f"{m}|{src}"][j]
                uk, sig = parent_scores(sxyz, pred, conf, spikes=spk)
                if fine:
                    cost, order = fine_cost(sxyz, uk), ranking(uk, sig, pol, rng, oracle)
                for b in FINE_BUDGETS if fine else BUDGETS:
                    r = shared.get(b)
                    if r is None:
                        keys = choose_fine(uk, cost, order, b) if fine else choose(uk, sig, pol, b, rng=rng, oracle_dyn=oracle)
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


def clearance_verdict(gain_m, sem, near, gain_ci):
    """Fixed in A7_PROTOCOL.md: 5 cm = one fine cell; dated note 5: the gain's 95% interval must exclude zero."""
    if gain_m < 0.05 or sem is None:
        return "detail does not improve free space"
    if gain_ci[0] <= 0:
        return "improvement not resolved on this sequence"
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
        total = lambda x: x[C] * x["probes"]                       # summed error: zero outside the probes, so the same cells
        same = {n: {b: seed_stats(res, k, SEEDS, lambda r: (total(r[n]["0.0"]) - total(r[n][b])) / (total(r[n]["0.0"]) - total(r[n]["1.0"])))
                    for b in ("0.05", *KEY, "0.5")} for n, _, _ in jobs}
        gain_ci = block_ci(rows, k, none, ("semantic", "1.0"))
        out["summary"][k] = {
            "refine_all_gain_m": gain, "share_of_gain": sh, "share_of_gain_same_cells": same,
            "ci": {"none - semantic@0.1": block_ci(rows, k, none, ("semantic", "0.1")),
                   "none - refine all": gain_ci,
                   "nearest@0.1 - semantic@0.1": block_ci(rows, k, ("nearest", "0.1"), ("semantic", "0.1")),
                   "random@0.1 - spike_density@0.1": block_ci(rows, k, ("random", "0.1"), ("spike_density", "0.1"))},
            "verdict": clearance_verdict(gain["mean"], sh["semantic"]["0.1"]["mean"], sh["nearest"]["0.1"]["mean"], gain_ci["ci95_m"])}
        print(k, json.dumps(out["summary"][k]["ci"], indent=1), out["summary"][k]["verdict"])
    save(f"clearance_{split}", out)


def truelabel(split):
    """Dated note 6: the map built from the sampled points with their TRUE labels, nothing or everything refined.
    What error is left is sampling and cell size, not missed movers."""
    _, raw = a6.dataset(split)
    with np.load(a6.NPZ.format(split)) as z:
        frames, index = z["frames"], z["index"]
    rows = {"0.0": [], "1.0": []}
    for j, f in enumerate(frames):
        seq, fi = raw.items[f]
        pts, lab = raw.full_labels(f, read_scan(os.path.join(raw.root, seq), raw.names[seq][fi]))
        ok = lab != 255
        ref = reference(pts[ok, :3].astype(np.float64), lab[ok])
        sxyz, gt = pts[index[j], :3].astype(np.float64), lab[index[j]]
        every = parent_scores(sxyz, np.where(gt == 255, 0, gt), np.ones(len(gt)))[0]
        rows["0.0"].append(evaluate_clearance(ref, sxyz, gt, every[:0]))
        rows["1.0"].append(evaluate_clearance(ref, sxyz, gt, every))
    res = {b: summarise_clearance(v) for b, v in rows.items()}
    print(json.dumps(res, indent=1))
    save(f"truelabel_{split}", {"split": split, "what": "true labels on the sampled points (unlabelled points ignored)", "results": res})


# ---------------------------------------------------------------- A7.3 all six blocks
BLOCKS = ("sa1", "sa2", "sa3", "fp1", "fp2", "fp3")


class BlockTap:
    """a6.SpikeTap for every block: mean count over channels, carried to the points by the 3-NN rule."""

    def __init__(self, model):
        self.out, self.levels = {}, None
        for kind, blocks in (("sa", model.sa), ("fp", model.fp)):
            for i, b in enumerate(blocks, 1):
                def hook(_m, _i, o, name=f"{kind}{i}", pool_k=kind == "sa", scale=float(getattr(b.net[-1], "scale", 1.0))):
                    self.out[name] = (o.amax(-1) if pool_k else o).mean(1, keepdim=True) / scale
                b.register_forward_hook(hook)
        geometry = model._geometry

        def tapped(xyz):
            g = geometry(xyz)
            self.levels = g[0]
            return g
        model._geometry = tapped

    def per_point(self):
        from avrlm.models.pointnet2_snn import gather, three_nn_weights
        lv, res = self.levels, {}
        where = {"sa1": lv[0][2], "sa2": lv[1][2], "sa3": lv[2][2], "fp1": lv[2][0], "fp2": lv[1][0]}
        for name, c in self.out.items():
            if name in where:
                idx, w = three_nn_weights(lv[0][0], where[name], 2048)
                c = (gather(c, idx) * w.unsqueeze(1)).sum(-1)
            res[name] = c[0, 0]
        return res


def extract_blocks(split):
    """The same points as runs/a6_spikes_<split>.npz; predictions, last SA and last FP must come out the same."""
    import torch
    from avrlm.train import network_input
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    path = f"runs/a7_blocks_{split}.npz"
    cfg, raw = a6.dataset(split)
    with np.load(a6.NPZ.format(split)) as z:
        d = {k: z[k] for k in z.files}
    out = {k: d[k] for k in ("frames", "index", "label")}
    for m, (name, ck, _) in a6.MODELS.items():
        net = a6.load(cfg, name, ck, "cuda")
        net.infer_T = 1
        tap, got = BlockTap(net), {b: [] for b in ("pred", *BLOCKS)}
        for j, f in enumerate(d["frames"]):
            seq, fi = raw.items[f]
            p = network_input(read_scan(os.path.join(raw.root, seq), raw.names[seq][fi])[0][d["index"][j]], raw.samp)
            with torch.no_grad():
                pred = net(torch.from_numpy(p.T.copy())[None].cuda()).sum(0)[0].argmax(0)
                for b, v in {"pred": pred, **tap.per_point()}.items():
                    got[b].append(v.cpu().numpy())
        got = {b: np.stack(v) for b, v in got.items()}
        same = (got["pred"] == d[f"{m}|pred"]).mean()
        gap = max(np.abs(got["sa3"] - d[f"{m}|sa"]).max(), np.abs(got["fp3"] - d[f"{m}|fp"]).max())
        print(f"{m}: predictions agree {same:.6f}, largest last-SA/last-FP difference {gap:.2e}", flush=True)
        if same < 0.999 or gap > 1e-3:
            raise SystemExit("does not reproduce the saved extraction; stop")
        out.update({f"{m}|{b}": got[b].astype(np.float32) for b in BLOCKS})
        out.update({f"{m}|{k}": d[f"{m}|{k}"] for k in ("pred", "conf")})
        del net
    np.savez_compressed(path, **out)
    return path


def auc(score_, pos):
    """P(a positive scores higher than a negative), ties count half."""
    from scipy.stats import rankdata
    n1, n0 = int(pos.sum()), int((~pos).sum())
    return float((rankdata(score_)[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def blocks_rule(g):
    """Dated note 7. g[name][budget] = 3-seed mean of the SNN. Returns (best block, test it?)."""
    best = max(BLOCKS, key=lambda b: np.mean([g[b][k] for k in KEY]))
    return best, bool(all(g[best][k] >= g["nearest"][k] + 0.10 - 1e-9 for k in KEY))


def blocks():
    path = extract_blocks("val")
    jobs = [("semantic", "semantic", None), ("nearest", "nearest", None)] + [(b, "spike_density", b) for b in BLOCKS]
    res = table(score("val", path, list(a6.MODELS), jobs, clearance=False))
    G = {k: {n: {b: seed_stats(res, k, SEEDS, lambda r: share(r[n], b, H)) for b in KEY} for n, _, _ in jobs} for k in ("snn", "q2")}
    old = json.load(open(a6.CHOICE))["G_per_seed"]
    gap = max(abs(share(res[m][new], b, H) - old[m][was][b]) for m in old for b in KEY
              for new, was in (("sa3", "spike_density_sa"), ("fp3", "spike_density_fp")))
    print(f"largest difference to spike_source_val.json: {gap:.2e}")
    if gap > 1e-6:
        raise SystemExit("does not reproduce spike_source_val.json; stop")
    _, raw = a6.dataset("val")
    with np.load(path) as z:
        d = {k: z[k] for k in z.files}
    near = np.stack([np.hypot(*read_scan(os.path.join(raw.root, raw.items[f][0]), raw.names[raw.items[f][0]][raw.items[f][1]])[0]
                              [d["index"][j], :2].T) <= 10 for j, f in enumerate(d["frames"])])
    use = near & (d["label"] != 255)
    A = {k: {b: {"per_seed": [auc(d[f"{k}_s{s}|{b}"][use], d["label"][use] == 2) for s in SEEDS]} for b in BLOCKS} for k in ("snn", "q2")}
    for k in A:
        for b in BLOCKS:
            A[k][b]["mean"] = float(np.mean(A[k][b]["per_seed"]))
    best, go = blocks_rule({n: {b: G["snn"][n][b]["mean"] for b in KEY} for n in ("nearest", *BLOCKS)})
    for k in G:
        for n in G[k]:
            print(f"{k:4s}{n:9s}", " ".join(f"{b}:{G[k][n][b]['mean']:.3f}+-{G[k][n][b]['std']:.3f}" for b in KEY),
                  f"AUC {A[k][n]['mean']:.3f}" if n in BLOCKS else "")
    print("best SNN block", best, "-> test it once" if go else "-> no extra test run")
    save("blocks_val", {"split": "val", "G_3seed": G, "auc_moving_vs_other_within_10m": A, "best_snn_block": best, "test_it": go,
                        "max_difference_to_spike_source_val": gap})


def blocks_test():
    """Dated note 7: the one block chosen on val, once on test."""
    v = json.load(open(f"{OUT}/blocks_val.json"))
    if not v["test_it"]:
        raise SystemExit("blocks_val.json says no test run")
    b0 = v["best_snn_block"]
    jobs = [(p, p, None) for p in ("semantic", "uncertainty", "nearest", "random")] + [("spike_density", "spike_density", b0)]
    res = table(score("test", extract_blocks("test"), list(a6.MODELS), jobs, clearance=False))
    out = {"split": "test", "block": b0, "note": "later test on the same sequence as A6.1b; block chosen on val", "results": res, "summary": {}}
    for k in ("snn", "q2"):
        g = {n: {b: seed_stats(res, k, SEEDS, lambda r: share(r[n], b, H)) for b in ("0.05", *KEY, "0.5")} for n, _, _ in jobs}
        m = {n: {b: g[n][b]["mean"] for b in KEY} for n in g}
        out["summary"][k] = {"G_3seed": g, "10_points_above_nearest": all(m["spike_density"][b] >= m["nearest"][b] + 0.10 - 1e-9 for b in KEY),
                             "within_10_points_of_semantic": all(m["spike_density"][b] >= m["semantic"][b] - 0.10 - 1e-9 for b in KEY)}
        for n in g:
            print(f"{k:4s}{n:14s}", " ".join(f"{b}:{x['mean']:.3f}+-{x['std']:.3f}" for b, x in g[n].items()))
        print(k, {q: x for q, x in out["summary"][k].items() if q != "G_3seed"})
    save("blocks_test", out)


# ---------------------------------------------------------------- step 1: simple controls, no network
CONTROLS = ("max_height", "height_range", "point_count", "mean_intensity")
MEMORY_CONTROLS = (*CONTROLS, "points_per_fine_cell")


def control_signals(sxyz, _gt, intensity):
    """One value per point, the same for all points of a 50 cm cell, so a cell's mean is the cell's value."""
    from avrlm.mapping.foveation import _key, fine_ij, parent_ij
    key = _key(parent_ij(sxyz[:, :2]))
    _, inv = np.unique(key, return_inverse=True)
    n, z = np.bincount(inv), sxyz[:, 2]
    hi, lo = np.full(len(n), -np.inf), np.full(len(n), np.inf)
    np.maximum.at(hi, inv, z)
    np.minimum.at(lo, inv, z)
    cell = dict(zip(CONTROLS, (hi, hi - lo, n.astype(float), np.bincount(inv, intensity.astype(np.float64)) / n)))
    _, first = np.unique(_key(fine_ij(sxyz[:, :2])), return_index=True)          # one point per occupied fine cell
    cell["points_per_fine_cell"] = n / np.bincount(inv[first], minlength=len(n))
    return {k: v[inv] for k, v in cell.items()}


def controls_rule(sa1, ctrl):
    """Dated note, step 1. sa1, ctrl: {budget: G}."""
    if all(sa1[b] >= ctrl[b] + 0.10 - 1e-9 for b in KEY):
        return "activity carries more than simple geometry"
    if all(ctrl[b] >= sa1[b] + 0.10 - 1e-9 for b in KEY):
        return "a hand-written rule does better than first-block activity"
    return "first-block activity does no better than a hand-written rule"


def controls(split):
    """G uses heights and TRUE labels only, so it does not depend on the network; snn_s0 only fills the map's labels."""
    jobs = [("nearest", "nearest", None)] + [(c, "spike_density", c) for c in CONTROLS]
    res = table(score(split, a6.NPZ.format(split), ["snn_s0"], jobs, extra=control_signals, clearance=False))["snn_s0"]
    g = {n: {b: share(r, b, H) for b in ("0.05", *KEY, "0.5")} for n, r in res.items()}
    act = json.load(open(f"{OUT}/blocks_{split}.json"))
    pick = lambda k: act["G_3seed"][k]["sa1"] if split == "val" else act["summary"][k]["G_3seed"]["spike_density"]
    sa1 = {k: {b: pick(k)[b]["mean"] for b in KEY} for k in ("snn", "q2")}
    best = max(CONTROLS, key=lambda c: np.mean([g[c][b] for b in KEY])) if split == "val" \
        else json.load(open(f"{OUT}/controls_val.json"))["best_control"]
    verdict = {k: controls_rule(sa1[k], g[best]) for k in sa1}
    for n in g:
        print(f"{n:15s}", " ".join(f"{b}:{v:.3f}" for b, v in g[n].items()))
    print("SA1", sa1, "\nbest control (val):", best, "\n", verdict)
    save(f"controls_{split}", {"split": split, "G": g, "sa1_3seed_mean": sa1, "best_control": best, "verdict": verdict, "results": res})


# ---------------------------------------------------------------- section A: equal memory
def g_ci(rows, a, b, n=2000, block=10):
    """G(a) - G(b) with a 95% interval; a, b = (models, policy, budget). Blocks of 10 neighbouring scans are
    resampled together, the same for all models, whose G are averaged."""
    def arr(models, pol, bud):                                               # model, (budget 0, bud, 1), scan, 2
        return np.array([[[[r["height_abs_err_sum_dynamic"], r["height_n_dynamic"]] for r in rows[(m, pol, x)]]
                          for x in ("0.0", bud, "1.0")] for m in models], float)
    A, B = arr(*a), arr(*b)
    scans = A.shape[2]
    blocks = np.array_split(np.arange(scans), max(1, scans // block))
    g = np.random.default_rng(0)

    def lead(ix):
        def G(M):
            s = M[:, :, ix].sum(2)
            e = s[..., 0] / np.maximum(s[..., 1], 1)
            return ((e[:, 0] - e[:, 1]) / (e[:, 0] - e[:, 2])).mean()
        return G(A) - G(B)
    boot = [lead(np.concatenate([blocks[k] for k in g.integers(0, len(blocks), len(blocks))])) for _ in range(n)]
    return {"lead": float(lead(np.arange(scans))), "ci95": [float(q) for q in np.percentile(boot, [2.5, 97.5])]}


def memory_rule(ci):
    """ci[budget] = g_ci of semantic minus the best control."""
    return all(ci[b]["lead"] >= 0.10 - 1e-9 and ci[b]["ci95"][0] > 0 for b in KEY)


def memory(split):
    """Uses the predictions and block activity already saved in runs/a7_blocks_<split>.npz."""
    npz, one = f"runs/a7_blocks_{split}.npz", ["snn_s0"]                     # heights do not depend on the network
    nets = [f"{k}_s{s}" for k in ("snn", "q2") for s in SEEDS]
    simple = [("nearest", "nearest", None), ("random", "random", None), ("oracle", "oracle", None)] \
        + [(c, "spike_density", c) for c in MEMORY_CONTROLS]
    learned = [("semantic", "semantic", None), ("uncertainty", "uncertainty", None), ("sa1", "spike_density", "sa1"),
               ("sa3", "spike_density", "sa3")]
    kw = {"clearance": False, "fine": True}
    rows = {**score(split, npz, one, simple, extra=control_signals, **kw), **score(split, npz, nets, learned, **kw)}
    res = table(rows)
    bs = [str(b) for b in FINE_BUDGETS[1:-1]]
    g = {n: {b: share(res["snn_s0"][n], b, H) for b in bs} for n, _, _ in simple}
    g.update({f"{k}_{n}": {b: seed_stats(res, k, SEEDS, lambda r: share(r[n], b, H)) for b in bs} for k in ("snn", "q2") for n, _, _ in learned})
    best = max(MEMORY_CONTROLS, key=lambda c: np.mean([g[c][b] for b in KEY])) if split == "val" \
        else json.load(open(f"{OUT}/memory_val.json"))["best_control"]
    ci = {k: {b: g_ci(rows, ([f"{k}_s{s}" for s in SEEDS], "semantic", b), (one, best, b)) for b in KEY} for k in ("snn", "q2")}
    used = {n: {b: seed_stats(res, k, sd, lambda r: r[n][b]["fine_cells_per_scan"] / (float(b) * r[n]["1.0"]["fine_cells_per_scan"]))["mean"]
                for b in bs} for k, sd, js in (("snn", (0,), simple), ("snn", SEEDS, learned)) for n, _, _ in js}
    out = {"split": split, "budget_used": used, "budget": "share of the near fine cells of the sampled points", "G": g, "best_control": best,
           "semantic_minus_best_control": ci, "guidance_beats_simple_rules": {k: memory_rule(ci[k]) for k in ci}, "results": res}
    for n, v in g.items():
        print(f"{n:22s}", " ".join(f"{b}:{x if isinstance(x, float) else x['mean']:.3f}" for b, x in v.items()))
    print("budget used:", {n: round(v["0.1"], 4) for n, v in used.items()})
    print("best control (val):", best, json.dumps(ci), out["guidance_beats_simple_rules"])
    save(f"memory_{split}", out)


# ---------------------------------------------------------------- A7.0 resolution of the tested layers
def perfect_signals(sxyz, gt, _intensity=None):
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
    done = f"results/{tag}/{tag}_{model}_s{s}.json"
    if os.path.exists(done):                                       # also a run recovered from its log (no test block)
        return json.load(open(done))
    init = f"runs/a4kd_w05_t2_pointnet2_snn_s{s}/best.pt" if kind == "snn" else f"runs/a4q2_pointnet2_q2_s{s}/best.pt"
    subprocess.run([sys.executable, "scripts/run_a3.py", "--tag", tag, "--config", "configs/a4_pointnet2.yaml",
                    "--models", model, "--seeds", str(s), "--epochs", "6", "--frame-stride", "3", "--workers", "2",
                    "--spike-levels", "3", "--init-from", init, "--distill-weight", "0.5", "--distill-temp", "2",
                    "--distill-teacher", f"runs/a4quick_pointnet2_ann_s{s}/best.pt", "--spike-attention", str(w)],
                   check=True, timeout=7200)            # a hung run is stopped; the caller tries again
    return json.load(open(done))


def extract_nets(split, nets):
    """nets[name] = (model kind, checkpoint)."""
    a6.MODELS, a6.NPZ = {k: (*v, None) for k, v in nets.items()}, "runs/a7_taught_{}.npz"
    a6.extract(split)
    return a6.NPZ.format(split)


def extract_taught(split, models):
    return extract_nets(split, {k: (f"pointnet2_{v[0]}", "runs/{}_{}_s{}/best.pt".format(*taught_name(*v))) for k, v in models.items()})


def val_miou_T1(nets):
    """Dated note 2: mIoU at T=1 on every val scan, the same sampled points for every network."""
    import torch
    from avrlm.train import TorchFrames, evaluate
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    out = {}
    for k, (name, ck) in nets.items():
        cfg, raw = a6.dataset("val")
        net = a6.load(cfg, name, ck, "cuda")
        net.infer_T = 1
        _, iou, miou = evaluate(net, torch.utils.data.DataLoader(TorchFrames(raw), batch_size=1), torch.device("cuda"))
        out[k] = {"miou": float(miou), "iou": [float(v) for v in iou], "scans": len(raw)}
        print(f"val T=1 {k}: mIoU {miou:.4f}", flush=True)
    return out


JOBS = [("semantic", "semantic", None), ("nearest", "nearest", None), ("spike_density", "spike_density", "fp")]


def passes(g):
    """Same bar as the title rule: within 0.10 of semantic and 0.10 above nearest, at both budgets."""
    return all(g["spike_density"][b] >= g["semantic"][b] - 0.10 - 1e-9
               and g["spike_density"][b] >= g["nearest"][b] + 0.10 - 1e-9 for b in KEY)


CONTROL = "results/a4rpr_w000/a4rpr_w000_pointnet2_snn_s0.json"


def teach():
    t4 = {"unmodified": json.load(open(BASE))["best_val_miou"], "control": json.load(open(CONTROL))["best_val_miou"]}
    t4.update({f"w{w}": train_taught("snn", w, 0)["best_val_miou"] for w in WEIGHTS})
    snn = "pointnet2_snn"
    nets = {f"w{w}": (snn, "runs/{}_{}_s{}/best.pt".format(*taught_name("snn", w, 0))) for w in WEIGHTS}
    nets["control"] = (snn, "runs/a4rpr_w000_pointnet2_snn_s0/best.pt")
    t1 = val_miou_T1({**nets, "unmodified": (snn, "runs/a4kd_w05_t2_pointnet2_snn_s0/best.pt")})
    res = table(score("val", extract_nets("val", nets), list(nets), JOBS, clearance=False))
    ref, curve = t1["unmodified"]["miou"], []
    for k in nets:
        g = {n: {b: share(res[k][n], b, H) for b in KEY} for n, _, _ in JOBS}
        curve.append({"name": k, "weight": 0.0 if k == "control" else float(k[1:]), "val_T1": t1[k], "best_val_miou_T4": t4[k],
                      "miou_ok": t1[k]["miou"] >= ref - 0.01, "G": g, "mean_G": float(np.mean(list(g["spike_density"].values()))),
                      "beats_nearest": all(g["spike_density"][b] >= g["nearest"][b] + 0.10 for b in KEY)})
    ok = [c for c in curve if c["name"] != "control" and c["miou_ok"] and c["beats_nearest"]]
    chosen = max(ok, key=lambda c: c["mean_G"])["weight"] if ok else None
    save("teach_val", {"rule": "A7_PROTOCOL.md A7.2 with dated note 2 (T=1)", "unmodified_val_T1": t1["unmodified"],
                       "unmodified_best_val_miou_T4": t4["unmodified"], "curve": curve, "chosen_weight": chosen, "go": chosen is not None})
    print(json.dumps(curve, indent=1), "GO, weight" if ok else "STOP: report as a one-seed negative", chosen)


def chosen_weight():
    c = json.load(open(f"{OUT}/teach_val.json"))
    if not c["go"]:
        raise SystemExit("teach_val.json says stop")
    return c["chosen_weight"]


def seed_runs(w):
    """Section B, 25 December: taught next to its weight-0 control, SNN first. SNN seed 0 has both already."""
    return [(kind, x, s) for kind, seeds in (("snn", (1, 2)), ("q2", SEEDS)) for s in seeds for x in (w, 0.0)]


RUN_MIN = 75                                            # a taught run took 56-59 min, the slowest similar one 71


def time_left_for_a_run(stop_at, now):
    """stop_at 'YYYY-MM-DD HH:MM' = when the PC goes off; now = datetime."""
    from datetime import datetime, timedelta
    return now + timedelta(minutes=RUN_MIN) <= datetime.strptime(stop_at.strip(), "%Y-%m-%d %H:%M")


def teach_seeds():
    """Finished runs are skipped. runs/PAUSE holds the queue between two runs (never inside one). runs/STOP_AT holds the
    time the PC goes off: no run starts that cannot finish before it. No such file: nothing starts."""
    from datetime import datetime
    for run in seed_runs(chosen_weight()):
        if os.path.exists("results/{0}/{0}_{1}_s{2}.json".format(*taught_name(*run))):
            continue
        if not time_left_for_a_run(open("runs/STOP_AT").read(), datetime.now()):
            print("STOPPED FOR TODAY, next:", *run, flush=True)
            return
        while os.path.exists("runs/PAUSE"):
            print("PAUSED", flush=True)
            time.sleep(20)
        train_taught(*run)
        print("RUN DONE", *run, flush=True)


def teach_test():
    raise SystemExit("dated notes 2 and 3: compare with the controls at T=1 before using this")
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
    ap.add_argument("cmd", choices=["clearance", "resolution", "truelabel", "blocks", "blocks-test", "controls", "memory", "teach", "teach-seeds", "teach-test"])
    ap.add_argument("--split", choices=["val", "test"], default="val")
    a = ap.parse_args()
    done = f"{OUT}/{a.cmd.replace('-', '_')}{'' if '-' in a.cmd else '_' + a.split}.json"
    if (a.split == "test" or a.cmd == "blocks-test") and os.path.exists(done):
        raise SystemExit(f"{done} exists; test runs are done once")
    {"clearance": lambda: clearance(a.split), "resolution": lambda: resolution(a.split), "truelabel": lambda: truelabel(a.split), "blocks": blocks, "blocks-test": blocks_test, "controls": lambda: controls(a.split), "memory": lambda: memory(a.split), "teach": teach,
     "teach-seeds": teach_seeds, "teach-test": teach_test}[a.cmd]()
