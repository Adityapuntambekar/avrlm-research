"""Training and evaluation harness (SPEC A3.1-A3.2).

One run = train on the train split, keep the checkpoint with the best val mIoU, then evaluate it on
the test split (sequence 02) and write results/a3/<run>.json with mIoU, per-class IoU, confusion
matrix, latency per frame and the A1 energy report.

Evaluation is on the sampled points of each scan (50 m crop, 0.1 m voxel, N points, fixed seed),
the same points every model sees; ignore-labelled points are excluded.
"""
import json
import math
import os
import platform
import random
import time

import numpy as np
import torch
import torch.nn as nn
import snntorch as snn
import yaml

from avrlm.data import KittiFormatDataset
from avrlm.energy import EnergyMeter
from avrlm.models import PointwiseSNN
from avrlm.models.pointnet2_snn import PointNet2SNN
from avrlm.models.twins import make_ann_twin, make_q2_twin

CLASSES = ["drivable", "static", "dynamic"]
IGNORE = 255
INTENSITY_SCALE = 255.0   # default: SemanticPOSS intensity is 0-255; a dataset can set sampling.intensity_scale


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def network_input(points, samp):
    """(N, 4) x, y, z, intensity -> (N, 4) float32 as the networks see it; samp = the dataset's `sampling` block.
    The only place where inputs are scaled: training, evaluation and every extraction use it."""
    p = points.astype(np.float32).copy()
    p[:, :3] /= float(samp["crop_m"])
    p[:, 3] /= float(samp.get("intensity_scale", INTENSITY_SCALE))
    return p


class TorchFrames(torch.utils.data.Dataset):
    """KittiFormatDataset item -> (features (4, N) float32, labels (N,) int64).
    Features: x, y, z divided by the crop radius, intensity by the dataset's scale (network_input)."""

    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        it = self.ds[i]
        p = network_input(it["points"], self.ds.samp)
        return torch.from_numpy(p.T.copy()), torch.from_numpy(it["labels"].astype(np.int64))


def _worker_init(worker_id):
    info = torch.utils.data.get_worker_info()
    info.dataset.ds.rng = np.random.default_rng(info.seed % (2 ** 32))


def build_model(cfg):
    m = dict(cfg["model"])
    name = m.pop("name")
    family, kind = name.rsplit("_", 1)
    if family == "pointwise":
        snn_model = PointwiseSNN(beta=m.get("beta", 0.9), num_steps=m.get("num_steps", 10))
    elif family == "pointnet2":
        m.pop("num_steps", None)
        for key in ("npoints", "radii_m"):
            if key in m:
                m[key] = tuple(m[key])
        snn_model = PointNet2SNN(**m)
    else:
        raise ValueError(name)
    if kind == "snn":
        return snn_model
    if kind == "ann":
        return make_ann_twin(snn_model)
    if kind == "q2":                       # 2-bit ANN twin (learned-step activations 0..3)
        return make_q2_twin(snn_model, 3)
    raise ValueError(name)


def logits_of(model, x):
    """(T, B, C, N) model output -> (B, C, N) logits: spike counts summed over T for an SNN,
    the single pre-activation step for the ANN twin."""
    return model(x).sum(0)


class RatePenalty:
    """Optional firing-rate penalty (off unless train.rate_penalty_weight > 0): weight * mean over
    hidden LIF layers of max(0, rate - target), where rate = mean spike value of that layer in the
    current forward. Keeps the graph, so it trains the network to fire less."""

    def __init__(self, model, weight, target, relative=None, calib_batches=20):
        self.weight, self.target, self.rates = weight, target, []
        # relative (e.g. 0.2): per-layer target = (1 - relative) x that layer's rate in the first
        # calib_batches training batches (no penalty during those), i.e. "20% fewer spikes than now"
        self.relative, self.calib_batches, self.calib = relative, calib_batches, []
        self.handles = [m.register_forward_hook(lambda _m, _i, out: self.rates.append(out.float().mean()))
                        for m in model.modules() if isinstance(m, snn.Leaky) and not m.output]

    def __call__(self):
        r = torch.stack(self.rates)
        self.rates = []
        if self.relative is not None and not torch.is_tensor(self.target):
            self.calib.append(r.detach())
            if len(self.calib) == self.calib_batches:
                self.target = (1 - self.relative) * torch.stack(self.calib).mean(0)
            return r.sum() * 0.0, float(r.mean())
        return self.weight * torch.clamp(r - self.target, min=0).mean(), float(r.mean())


class SpikeAttentionLoss:
    """A7.2 (off unless train.spike_attention_weight > 0): teaches the last FP block to spike more on
    moving points. r = a point's mean spike count over channels (2-bit ANN: activation level). Per scan,
    up to `pairs` moving and background points are drawn and every pair pays
    max(0, margin - (r_moving - r_background)). Scans without moving points are skipped."""

    def __init__(self, model, weight, margin=0.3, pairs=512):
        self.weight, self.margin, self.pairs, self.out = weight, margin, pairs, None
        self.act = model.fp[-1].net[-1]
        self.handle = model.fp[-1].register_forward_hook(lambda _m, _i, o: setattr(self, "out", o))

    def __call__(self, labels):
        scale = getattr(self.act, "scale", None)                 # 2-bit ANN step size
        r = self.out.float().mean(1) / (scale.detach().float() if torch.is_tensor(scale) else 1.0)
        self.out, terms = None, []
        for ri, yi in zip(r, labels):
            mov, bg = ri[yi == 2], ri[(yi != 2) & (yi != IGNORE)]
            if len(mov) and len(bg):
                mov = mov[torch.randperm(len(mov), device=mov.device)[:self.pairs]]
                bg = bg[torch.randperm(len(bg), device=bg.device)[:self.pairs]]
                terms.append(torch.clamp(self.margin - (mov[:, None] - bg[None]), min=0).mean())
        return self.weight * torch.stack(terms).mean() if terms else r.sum() * 0.0


def distill_loss(student_logits, teacher_logits, temperature):
    """Hinton-style KD: T^2 * KL(softmax(teacher / T) || softmax(student / T)), mean over points.
    logits (B, C, N)."""
    t = temperature
    lp_s = torch.log_softmax(student_logits / t, 1)
    lp_t = torch.log_softmax(teacher_logits / t, 1)
    return t * t * (lp_t.exp() * (lp_t - lp_s)).sum(1).mean()


def class_weights(stats_path, n_classes=3):
    st = json.load(open(stats_path))["splits"]["train"]["fraction_of_labelled"]
    f = np.array([st[c] for c in CLASSES[:n_classes]])
    w = 1.0 / np.sqrt(f)
    return (w / w.mean()).tolist()


def confusion(pred, lab, n=3):
    m = lab != IGNORE
    return np.bincount(n * lab[m] + pred[m], minlength=n * n).reshape(n, n)


def iou_from_conf(cm):
    tp = np.diag(cm).astype(float)
    denom = cm.sum(0) + cm.sum(1) - tp
    iou = np.where(denom > 0, tp / np.maximum(denom, 1), np.nan)
    return iou, float(np.nanmean(iou))


@torch.no_grad()
def evaluate(model, loader, device, amp_dtype=None, max_batches=None):
    model.eval()
    cm = np.zeros((3, 3), np.int64)
    for b, (x, y) in enumerate(loader):
        if max_batches is not None and b >= max_batches:
            break
        x = x.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            pred = logits_of(model, x).argmax(1).cpu().numpy()
        cm += confusion(pred.ravel(), y.numpy().ravel())
    iou, miou = iou_from_conf(cm)
    return cm, iou, miou


@torch.no_grad()
def latency_ms(model, x1, device, amp_dtype=None, reps=20):
    model.eval()
    x1 = x1.to(device)
    for _ in range(3):
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            model(x1)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(reps):
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            model(x1)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t) / reps * 1000


@torch.no_grad()
def energy_report(model, x1):
    """A1 EnergyMeter on one test frame, on CPU in fp32 (counts do not depend on the device)."""
    m = model.to("cpu").float().eval()
    meter = EnergyMeter(m)
    m(x1.cpu().float())
    rep = meter.report()
    meter.detach()
    return rep


def run(cfg, out_dir="results/a3", runs_dir="runs", log=print):
    set_seed(cfg["seed"])
    name = cfg["run_name"]
    device = torch.device("cuda" if torch.cuda.is_available() and cfg.get("device", "auto") != "cpu" else "cpu")
    is_ann = cfg["model"]["name"].endswith(("_ann", "_q2"))
    amp_dtype = torch.bfloat16 if (is_ann and device.type == "cuda" and cfg["train"].get("amp", True)) else None

    data_cfg = cfg["data"]
    n_pts = data_cfg.get("num_points")
    dsets = {s: KittiFormatDataset(data_cfg["root"], data_cfg["config"], split=s, num_points=n_pts,
                                   seed=cfg["seed"] + k)
             for k, s in enumerate(("train", "val", "test"))}
    dsets["val"]._moving = dsets["train"]._moving   # same sequences: compute motion labels once
    for ds in dsets.values():              # before workers fork/spawn
        for seq in ds.names:
            ds.moving(seq)
    stride = data_cfg.get("train_frame_stride", 1)   # consecutive 10 Hz scans are near-duplicates
    if stride and stride > 1:
        dsets["train"].items = dsets["train"].items[::stride]
    lim = data_cfg.get("limit_frames")
    if lim:
        for ds in dsets.values():
            ds.items = ds.items[:lim]
    bs, nw = cfg["train"]["batch_size"], data_cfg.get("num_workers", 0)
    mk = lambda s, shuffle, b: torch.utils.data.DataLoader(
        TorchFrames(dsets[s]), batch_size=b, shuffle=shuffle, num_workers=nw, pin_memory=device.type == "cuda",
        worker_init_fn=_worker_init if nw else None, persistent_workers=bool(nw), drop_last=shuffle)
    train_dl, val_dl, test_dl = mk("train", True, bs), mk("val", False, bs), mk("test", False, 1)

    model = build_model(cfg).to(device)
    init = cfg["train"].get("init_from")
    if init:                               # e.g. the trained ANN twin: same layers, no LIF buffers
        res = model.load_state_dict(torch.load(init, map_location=device, weights_only=True), strict=False)
        lif_bufs = ("beta", "threshold", "graded_spikes_factor", "reset_mechanism_val", "scale", "initialised")
        bad = [k for k in res.missing_keys if k.rsplit(".", 1)[-1] not in lif_bufs]
        if bad or res.unexpected_keys:
            raise ValueError(f"init_from {init}: missing {bad}, unexpected {res.unexpected_keys}")
        log(f"[{name}] initialised from {init} ({len(res.missing_keys)} LIF buffers kept at their defaults)")
    w = torch.tensor(class_weights(data_cfg["class_stats"]), device=device)
    crit = nn.CrossEntropyLoss(weight=w, ignore_index=IGNORE)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"], weight_decay=cfg["train"].get("weight_decay", 1e-4))
    epochs = cfg["train"]["epochs"]
    steps = epochs * max(1, len(train_dl))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    clip = cfg["train"].get("grad_clip", 1.0)

    ckpt_dir = os.path.join(runs_dir, name)
    os.makedirs(ckpt_dir, exist_ok=True)
    kd_w = float(cfg["train"].get("distill_weight", 0.0))
    teacher = None
    if kd_w > 0:                           # frozen trained ANN twin as teacher (off by default)
        tcfg = json.loads(json.dumps(cfg))
        tcfg["model"]["name"] = cfg["train"].get("distill_teacher_model", "pointnet2_ann")
        teacher = build_model(tcfg).to(device)
        teacher.load_state_dict(torch.load(cfg["train"]["distill_teacher"], map_location=device, weights_only=True))
        teacher.eval().requires_grad_(False)
        kd_t = float(cfg["train"].get("distill_temperature", 2.0))
        log(f"[{name}] distillation from {cfg['train']['distill_teacher']}: weight {kd_w}, temperature {kd_t}")
    rp_w = float(cfg["train"].get("rate_penalty_weight", 0.0))
    rp_rel = cfg["train"].get("rate_penalty_relative")
    penalty = (RatePenalty(model, rp_w, float(cfg["train"].get("rate_penalty_target", 0.125)),
                           relative=float(rp_rel) if rp_rel is not None else None)
               if (rp_w > 0 or rp_rel is not None) and not is_ann else None)
    sa_w = float(cfg["train"].get("spike_attention_weight", 0.0))
    attention = SpikeAttentionLoss(model, sa_w) if sa_w > 0 else None
    best, history, t0 = -1.0, [], time.time()
    for ep in range(epochs):
        model.train()
        tot, nb, rates = 0.0, 0, []
        for x, y in train_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = logits_of(model, x).float()
                loss = crit(logits, y)
            if teacher is not None:
                with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    t_logits = logits_of(teacher, x).float()
                loss = (1 - kd_w) * loss + kd_w * distill_loss(logits, t_logits, kd_t)
            if penalty is not None:
                pen, rate = penalty()
                loss = loss + pen
                rates.append(rate)
            if attention is not None:
                loss = loss + attention(y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
            sched.step()
            tot += loss.item()
            nb += 1
        if penalty is not None:
            penalty.rates = []                 # drop rates recorded during validation
        _, viou, vmiou = evaluate(model, val_dl, device, amp_dtype)
        val_rate = None
        if penalty is not None:
            val_rate = float(torch.stack(penalty.rates).mean()) if penalty.rates else None
            penalty.rates = []
        history.append({"epoch": ep + 1, "train_loss": tot / max(1, nb), "val_miou": vmiou,
                        "train_firing_rate": float(np.mean(rates)) if rates else None,
                        "val_firing_rate": val_rate,
                        "val_iou": dict(zip(CLASSES, [None if np.isnan(v) else float(v) for v in viou]))})
        log(f"[{name}] epoch {ep + 1}/{epochs} loss {tot / max(1, nb):.4f} val mIoU {vmiou:.4f} "
            f"({', '.join(f'{c} {v:.3f}' for c, v in zip(CLASSES, viou))}) {time.time() - t0:.0f}s")
        if vmiou > best:
            best = vmiou
            torch.save(model.state_dict(), os.path.join(ckpt_dir, "best.pt"))

    del train_dl, val_dl                   # ends their worker processes: the test workers need the memory (WinError 1455)
    model.load_state_dict(torch.load(os.path.join(ckpt_dir, "best.pt"), map_location=device, weights_only=True))
    cm, iou, miou = evaluate(model, test_dl, device, amp_dtype)
    x1 = next(iter(test_dl))[0]
    lat = latency_ms(model, x1, device, amp_dtype)
    energy = energy_report(model, x1)
    out = {
        "run": name, "model": cfg["model"], "seed": cfg["seed"], "config": cfg,
        "device": str(device), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "amp": str(amp_dtype) if amp_dtype else None, "torch": torch.__version__, "python": platform.python_version(),
        "eval_points": "sampled points per scan (crop/voxel/N as in config), ignore excluded",
        "test": {"split": "test", "frames": len(dsets["test"]), "miou": miou,
                 "iou": dict(zip(CLASSES, [None if np.isnan(v) else float(v) for v in iou])),
                 "confusion_rows_true_cols_pred": cm.tolist()},
        "best_val_miou": best, "history": history,
        "latency_ms_per_frame": lat, "latency_note": f"batch 1, {x1.shape[-1]} points, forward only",
        "energy_per_frame": energy["totals"], "energy_layers": energy["layers"],
        "train_minutes": (time.time() - t0) / 60, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"{name}.json"), "w") as f:
        json.dump(out, f, indent=2)
    log(f"[{name}] TEST mIoU {miou:.4f} ({', '.join(f'{c} {v:.3f}' for c, v in zip(CLASSES, iou))}); "
        f"latency {lat:.2f} ms; wrote {out_dir}/{name}.json")
    return out


def load_cfg(path, **overrides):
    cfg = yaml.safe_load(open(path))
    for k, v in overrides.items():
        if v is None:
            continue
        node = cfg
        keys = k.split(".")
        for kk in keys[:-1]:
            node = node.setdefault(kk, {})
        node[keys[-1]] = v
    return cfg
