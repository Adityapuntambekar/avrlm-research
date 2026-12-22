"""ANN twin of a spiking model (SPEC A3.3): same layers, LIF -> ReLU, T -> 1.

The twin keeps the SNN's forward() code. Each snntorch Leaky layer is replaced by a module with
the same call interface: hidden layers become ReLU; the output layer (Leaky with output=True,
which returns (spk, mem)) becomes an identity that returns (x, x), so the last synaptic layer's
pre-activation is used as logits. num_steps is set to 1, so the forward returns a stack of
length 1, shape (1, B, C, N).
"""
import copy
import math

import torch
import torch.nn as nn
import snntorch as snn


class _ReLU(nn.ReLU):
    pass


class _OutputIdentity(nn.Module):
    def forward(self, x):
        return x, x


def make_ann_twin(snn_model: nn.Module) -> nn.Module:
    for mod in snn_model.modules():       # drop membrane state from earlier forwards (not deep-copyable)
        if isinstance(mod, snn.Leaky):
            mod.reset_mem()
    twin = copy.deepcopy(snn_model)

    def swap(module):
        for name, child in module.named_children():
            if isinstance(child, snn.Leaky):
                setattr(module, name, _OutputIdentity() if child.output else _ReLU())
            else:
                swap(child)

    swap(twin)
    if hasattr(twin, "num_steps"):
        twin.num_steps = 1
    twin.is_ann_twin = True
    return twin


class LSQAct(nn.Module):
    """2-bit unsigned activation with a learned step (LSQ, Esser et al. 2020): out = s * c with
    c = clamp(round(x / s), 0, levels). Straight-through rounding; s gets the LSQ gradient scale
    1 / sqrt(numel * levels) and is initialised from the first batch it sees (2 mean|x| / sqrt(levels)).
    Output values are c * s, so the energy meter prices them as c accumulates (avrlm.energy._count_scale)."""

    def __init__(self, levels=3):
        super().__init__()
        self.levels = levels
        self.scale = nn.Parameter(torch.tensor(1.0))
        self.register_buffer("initialised", torch.tensor(False))

    def forward(self, x):
        if not bool(self.initialised):
            with torch.no_grad():
                self.scale.fill_(float(2 * x.detach().float().abs().mean() / math.sqrt(self.levels)) + 1e-8)
                self.initialised.fill_(True)
        g = 1.0 / math.sqrt(x.numel() * self.levels)
        s = (self.scale - self.scale * g).detach() + self.scale * g
        v = torch.clamp(x / s, 0, self.levels)
        c = (torch.round(v) - v).detach() + v
        return c * s


def make_q2_twin(snn_model: nn.Module, levels=3) -> nn.Module:
    """The ANN twin with every hidden ReLU replaced by a learned-step 2-bit activation (0..levels)."""
    twin = make_ann_twin(snn_model)

    def swap(module):
        for name, child in module.named_children():
            if isinstance(child, _ReLU):
                setattr(module, name, LSQAct(levels))
            else:
                swap(child)

    swap(twin)
    twin.is_q2_twin = True
    return twin
