"""ANN twin of a spiking model (SPEC A3.3): same layers, LIF -> ReLU, T -> 1.

The twin keeps the SNN's forward() code. Each snntorch Leaky layer is replaced by a module with
the same call interface: hidden layers become ReLU; the output layer (Leaky with output=True,
which returns (spk, mem)) becomes an identity that returns (x, x), so the last synaptic layer's
pre-activation is used as logits. num_steps is set to 1, so the forward returns a stack of
length 1, shape (1, B, C, N).
"""
import copy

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
