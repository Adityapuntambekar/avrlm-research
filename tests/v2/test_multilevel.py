"""Multi-level spikes (0..3 per timestep): neuron behaviour and energy counting."""
import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate

from avrlm.energy import EnergyMeter
from avrlm.models.pointnet2_snn import MultiLevelLeaky, PointNet2SNN


def _seq(T=6):
    return torch.randn(T, 4, 32, generator=torch.Generator().manual_seed(0)) * 1.5


def _run(neuron, xs):
    neuron.reset_mem()
    return torch.stack([neuron(x) for x in xs])


def test_one_level_equals_leaky():
    kw = dict(beta=0.9, threshold=0.5, spike_grad=surrogate.fast_sigmoid(), init_hidden=True)
    a = _run(snn.Leaky(**kw), _seq())
    b = _run(MultiLevelLeaky(**kw, levels=1), _seq())
    assert torch.equal(a, b)


def test_three_levels_count_and_reset():
    n = MultiLevelLeaky(beta=0.9, threshold=0.5, spike_grad=surrogate.fast_sigmoid(), init_hidden=True, levels=3)
    n.reset_mem()
    x = torch.tensor([[0.2, 0.7, 1.2, 1.7, 5.0]])
    spk = n(x)
    assert spk.tolist() == [[0.0, 1.0, 2.0, 3.0, 3.0]]
    # snntorch applies the reset on the next step: mem = beta * mem + input - count * threshold
    n(torch.zeros_like(x))
    assert torch.allclose(n.mem, 0.9 * x - spk * 0.5)


def test_three_levels_have_gradient():
    n = MultiLevelLeaky(beta=0.9, threshold=0.5, spike_grad=surrogate.fast_sigmoid(), init_hidden=True, levels=3)
    n.reset_mem()
    x = torch.linspace(-0.5, 2.0, 50).unsqueeze(0).requires_grad_()
    n(x).sum().backward()
    assert (x.grad > 0).all()


class _Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Conv1d(2, 5, 1, bias=False)

    def forward(self, x):
        return self.fc(x)


def test_meter_counts_levels_as_accumulates():
    m = _Tiny()
    meter = EnergyMeter(m)
    x = torch.tensor([[[0.0, 1.0, 3.0], [2.0, 0.0, 1.0]]])     # spike counts, sum 7
    with torch.no_grad():
        m(x)
    lay = meter.report()["layers"][0]
    assert lay["input"] == "spikes" and lay["snn_ac"] == 7 * 5 and lay["snn_mac"] == 0


def test_model_with_levels_builds_and_runs():
    torch.manual_seed(0)
    m = PointNet2SNN(npoints=(64, 16, 4), radii_m=(0.3, 0.6, 1.2), k=8, coord_scale_m=1.0,
                     widths=((8, 8, 16), (16, 16, 32), (32, 32, 64)), fp_widths=((32, 32), (16, 16), (16, 16)),
                     threshold=0.1, chunk=64, spike_levels=3).eval()
    meter = EnergyMeter(m)
    with torch.no_grad():
        m(torch.rand(2, 4, 256) * 2 - 1)
    rep = meter.report()
    assert any(isinstance(x, MultiLevelLeaky) for x in m.modules())
    assert rep["totals"]["mean_firing_rate"] > 0
