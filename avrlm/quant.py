"""Simulated int8 post-training quantisation (step 4, 2026-12-16), plain PyTorch.

- Weights of every Conv1d/Conv2d: symmetric int8, one scale per output channel (max |w| / 127).
  Per-channel scaling commutes with the per-channel BatchNorm that follows, so this equals
  quantising the BN-folded weights. Quantise BEFORE split_spiking_inputs so the split pieces of one
  layer share their channel scale (one accumulator in hardware).
- Conv inputs: binary (spike) inputs are exact in int8 and left alone. Analog inputs get one int8
  scale per layer, calibrated on non-test scans: the 99.99th percentile of |x|; unsigned [0, 255]
  if the input was never negative during calibration (ReLU outputs), else signed [-127, 127].
- Not quantised (as in the plan): geometry (FPS, neighbour search, 3-NN weights), BN shift / bias
  (int32 in hardware), LIF membranes and the readout (int32 accumulators).
"""
import torch
import torch.nn as nn

_CONV = (nn.Conv1d, nn.Conv2d)


@torch.no_grad()
def quantize_weights_(model):
    for m in model.modules():
        if isinstance(m, _CONV):
            w = m.weight
            s = w.abs().amax(dim=tuple(range(1, w.dim())), keepdim=True).clamp(min=1e-12) / 127
            w.copy_(torch.round(w / s).clamp(-127, 127) * s)
    return model


def _binary(x):
    """Spike counts (0..3) are exact in int8: leave them alone."""
    return bool(((x >= 0) & (x <= 3) & (x == torch.round(x))).all())


class ActQuant:
    """calibrate(): run calibration forwards inside `with aq.calibrating():`; then aq.enable()."""

    def __init__(self, model, percentile=99.99):
        self.model, self.pct = model, percentile
        self.stats, self.scales, self.handles, self.mode = {}, {}, [], None
        for name, m in model.named_modules():
            if isinstance(m, _CONV):
                self.handles.append(m.register_forward_pre_hook(self._hook(name)))

    def _hook(self, name):
        def hook(_m, args):
            x = args[0]
            if self.mode is None or _binary(x):
                return None
            if self.mode == "calib":
                st = self.stats.setdefault(name, {"absq": [], "min": float("inf")})
                flat = x.detach().abs().flatten().float()
                if flat.numel() > 2_000_000:              # quantile has an input-size limit
                    flat = flat[torch.randint(0, flat.numel(), (2_000_000,), device=flat.device)]
                st["absq"].append(float(torch.quantile(flat, self.pct / 100)))
                st["min"] = min(st["min"], float(x.min()))
                return None
            sc = self.scales.get(name)
            if sc is None:                               # never analog during calibration
                return None
            scale, lo, hi = sc
            return (torch.round(x / scale).clamp(lo, hi) * scale,) + tuple(args[1:])
        return hook

    def calibrating(self):
        aq = self

        class _Ctx:
            def __enter__(self):
                aq.mode = "calib"

            def __exit__(self, *exc):
                aq.mode = None
                for name, st in aq.stats.items():
                    q = max(sum(st["absq"]) / len(st["absq"]), 1e-12)
                    aq.scales[name] = (q / 255, 0, 255) if st["min"] >= 0 else (q / 127, -127, 127)
        return _Ctx()

    def enable(self):
        self.mode = "quant"

    def remove(self):
        for h in self.handles:
            h.remove()
