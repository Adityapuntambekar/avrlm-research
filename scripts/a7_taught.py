"""A7 section B: are taught spikes better at showing where to look? Rules: docs/v2/A7_PROTOCOL.md, 25 December and its addition.

  python scripts/a7_taught.py --split val    # GPU + CPU: checks the whole path and reproduces `teach`; no rule is judged
  python scripts/a7_taught.py --split test   # GPU + CPU: `teach-test`, once, only after all ten trainings and the val check
Needs results/a7/memory_val.json (best control). T=1, every 5th scan for the maps, every scan for mIoU.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import scripts.a6_spikes as a6  # noqa: E402
import scripts.a7_paper as a7  # noqa: E402
from avrlm.train import TorchFrames, evaluate  # noqa: E402

KEY, SEEDS = a7.KEY, a7.SEEDS
A6_NPZ = a6.NPZ
JOBS = [("semantic", "semantic", None), ("spikes", "spike_density", "fp"), ("moving_prob", "spike_density", "pdyn")]


def run_of(kind, taught, s):
    """(tag, model, seed). SNN seed 0's control is the weight-0 run of the penalty study (dated note 3, 24 December)."""
    return ("a4rpr_w000", "pointnet2_snn", 0) if (kind, taught, s) == ("snn", False, 0) else a7.taught_name(kind, 1.0 if taught else 0.0, s)


NETS = {f"{k}{'T' if t else 'C'}_s{s}": run_of(k, t, s) for k in ("snn", "q2") for t in (True, False) for s in SEEDS}


def five(ci):
    """Addition of 25 December, point 3. ci = g_ci of taught spikes minus the other ranking."""
    lead, (lo, hi) = ci["lead"], ci["ci95"]
    if lead >= 0.05 - 1e-9 and lo > 0:
        return "better"
    if lead <= -0.05 + 1e-9 and hi < 0:
        return "worse"
    return "as good as" if lo > -0.05 and hi < 0.05 else "not resolved"


def verdicts(ci):
    """ci[name][budget] for best_control, semantic_control_net, semantic_taught_net, prob_control_net, prob_taught_net."""
    shows = all(ci["best_control"][b]["lead"] >= 0.10 - 1e-9 and ci["best_control"][b]["ci95"][0] > 0
                and all(ci[n][b]["lead"] >= -0.10 - 1e-9 for n in ("semantic_control_net", "semantic_taught_net")) for b in KEY)
    v = {n: {b: five(ci[n][b]) for b in KEY} for n in ("prob_control_net", "prob_taught_net")}
    both = {n: next(iter(set(x.values()))) if len(set(x.values())) == 1 else "budgets disagree, no overall claim" for n, x in v.items()}
    if both["prob_control_net"] == both["prob_taught_net"] == "better":
        text = "better than the network's own moving score"
    elif both["prob_control_net"] == "better":
        text = "the teaching loss helps the network; the spikes are not a better read-out"
    else:
        text = "no claim over the network's own moving score; see the two comparisons"
    return {"spikes_can_be_taught_to_show_where_to_look": shows, "five_point": v, "overall": both, "own_moving_score": text}


def check_trainings():
    """All ten new runs and the two older ones: six epochs, finite losses, weights on disk."""
    bad = []
    for n, (tag, model, s) in NETS.items():
        f, w = f"results/{tag}/{tag}_{model}_s{s}.json", f"runs/{tag}_{model}_s{s}/best.pt"
        h = json.load(open(f))["history"] if os.path.exists(f) else []
        if len(h) != 6 or not all(np.isfinite([e["train_loss"], e["val_miou"]]).all() for e in h) or not os.path.exists(w):
            bad.append(n)
    if bad:
        raise SystemExit(f"trainings missing or broken: {bad}; no evaluation")


def accuracy(split):
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    out = {}
    for n, (tag, model, s) in NETS.items():
        cfg, raw = a6.dataset(split)                                  # a new dataset each time: the same points for all
        net = a6.load(cfg, model, f"runs/{tag}_{model}_s{s}/best.pt", "cuda")
        net.infer_T = 1
        _, iou, miou = evaluate(net, torch.utils.data.DataLoader(TorchFrames(raw), batch_size=1), torch.device("cuda"))
        out[n] = {"miou": float(miou), "dynamic": float(iou[2])}
        print(f"{split} accuracy {n} done", flush=True)
    return out


def judge(rows, best, kind):
    t, c = [f"{kind}T_s{s}" for s in SEEDS], [f"{kind}C_s{s}" for s in SEEDS]
    other = {"best_control": (["snnT_s0"], best), "semantic_control_net": (c, "semantic"), "semantic_taught_net": (t, "semantic"),
             "prob_control_net": (c, "moving_prob"), "prob_taught_net": (t, "moving_prob"), "spikes_control_net": (c, "spikes")}
    ci = {n: {b: a7.g_ci(rows, (t, "spikes", b), (*o, b)) for b in KEY} for n, o in other.items()}
    every = {c: {b: a7.g_ci(rows, (t, "spikes", b), (["snnT_s0"], c, b)) for b in KEY} for c in a7.MEMORY_CONTROLS}
    return {"taught_spikes_minus": ci, "verdicts": verdicts(ci), "descriptive_taught_spikes_minus_every_control": every}


def main(split):
    done = f"{a7.OUT}/taught_{split}.json"
    if split == "test" and os.path.exists(done):
        raise SystemExit(f"{done} exists; the test run is done once")
    if split == "test" and not json.load(open(f"{a7.OUT}/taught_val.json"))["checks_passed"]:
        raise SystemExit("the val check did not pass; no test run")
    check_trainings()
    best = json.load(open(f"{a7.OUT}/memory_val.json"))["best_control"]
    npz = a7.extract_nets(split, {n: (m, f"runs/{t}_{m}_s{s}/best.pt") for n, (t, m, s) in NETS.items()})
    with np.load(npz) as z, np.load(A6_NPZ.format(split)) as old:
        same = bool((z["index"] == old["index"]).all())
    simple = [("nearest", "nearest", None)] + [(c, "spike_density", c) for c in a7.MEMORY_CONTROLS]
    out = {"split": split, "weight": 1.0, "best_control": best, "same_points_as_section_A": same, "T": 1}
    for name, fine in (("equal_memory", True), ("coarse_cells", False)):       # the second one descriptive, as judged before
        rows = {**a7.score(split, npz, ["snnT_s0"], simple, extra=a7.control_signals, clearance=False, fine=fine),
                **a7.score(split, npz, list(NETS), JOBS, clearance=False, fine=fine)}
        res, bs = a7.table(rows), [str(b) for b in (a7.FINE_BUDGETS if fine else a7.BUDGETS)[1:-1]]
        g = {n: {b: a7.share(res["snnT_s0"][n], b, a7.H) for b in bs} for n, _, _ in simple}
        g.update({f"{k}_{n}": {b: a7.seed_stats(res, k, SEEDS, lambda r: a7.share(r[n], b, a7.H)) for b in bs}
                  for k in ("snnT", "snnC", "q2T", "q2C") for n, _, _ in JOBS})
        out[name] = {"G": g, "results": res}
        if fine:
            out[name].update({k: judge(rows, best, k) for k in ("snn", "q2")})
    ref = json.load(open(f"{a7.OUT}/memory_{split}.json"))["G"][best]
    ok = same and all(abs(out["equal_memory"]["G"][best][b] - ref[b]) < 1e-9 for b in KEY)
    if split == "val":                                                         # seed 0 was scored by `teach` already
        old = {c["name"]: c["G"]["spike_density"] for c in json.load(open(f"{a7.OUT}/teach_val.json"))["curve"]}
        new = out["coarse_cells"]["G"]
        ok &= all(abs(new[f"{k}_spikes"][b]["per_seed"][0] - old[n][b]) < 0.01 for k, n in (("snnT", "w1.0"), ("snnC", "control")) for b in KEY)
    out["checks_passed"] = bool(ok)
    acc = accuracy(split)
    out["accuracy_T1"] = acc
    out["cost_taught_minus_control"] = {k: {m: [acc[f"{k}T_s{s}"][m] - acc[f"{k}C_s{s}"][m] for s in SEEDS] for m in ("miou", "dynamic")}
                                        for k in ("snn", "q2")}
    if split == "test":
        out["claim_is_about_activity_in_general"] = all(
            out["equal_memory"][k]["verdicts"]["spikes_can_be_taught_to_show_where_to_look"] for k in ("snn", "q2"))
        print(json.dumps({k: out["equal_memory"][k]["verdicts"] for k in ("snn", "q2")}, indent=1))
    a7.save(f"taught_{split}", out)
    print("checks passed:", out["checks_passed"])
    if not ok:
        raise SystemExit("checks failed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], required=True)
    main(ap.parse_args().split)
