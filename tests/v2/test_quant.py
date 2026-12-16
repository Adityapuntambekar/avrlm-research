"""Simulated int8 PTQ (avrlm/quant.py)."""
import copy

import torch

from avrlm.models.pointnet2_snn import PointNet2SNN, split_spiking_inputs
from avrlm.models.twins import make_ann_twin
from avrlm.quant import ActQuant, quantize_weights_


def _model():
    torch.manual_seed(0)
    return PointNet2SNN(npoints=(64, 16, 4), radii_m=(0.3, 0.6, 1.2), k=8, coord_scale_m=1.0,
                        widths=((8, 8, 16), (16, 16, 32), (32, 32, 64)), fp_widths=((32, 32), (16, 16), (16, 16)),
                        threshold=0.3, chunk=64).eval()


def _x(seed=1):
    return torch.rand(2, 4, 256, generator=torch.Generator().manual_seed(seed)) * 2 - 1


def test_weights_have_at_most_255_levels_per_channel():
    m = quantize_weights_(_model())
    w = m.sa[1].net[0].weight
    for c in range(w.shape[0]):
        assert torch.unique(w[c]).numel() <= 255


def test_twin_int8_close_but_not_identical():
    t = make_ann_twin(_model())
    q = quantize_weights_(copy.deepcopy(t))
    aq = ActQuant(q)
    with torch.no_grad(), aq.calibrating():
        q(_x(5))
    aq.enable()
    with torch.no_grad():
        a, b = t(_x()), q(_x())
    rel = (a - b).abs().max() / a.abs().max()
    assert 0 < rel < 0.1
    assert any(s[1] == 0 for s in aq.scales.values())        # ReLU inputs got the unsigned range


def test_snn_spike_inputs_untouched_and_split_after_quant_exact():
    m = _model()
    q = quantize_weights_(copy.deepcopy(m))
    aq = ActQuant(q)
    with torch.no_grad(), aq.calibrating():
        q(_x(5))
    # only analog layers were calibrated: level-0 SA conv, and FP convs that see blended/raw values
    assert "sa.0.net.0" in aq.scales and "sa.1.net.3" not in aq.scales
    s = split_spiking_inputs(copy.deepcopy(q))
    with torch.no_grad():
        assert torch.allclose(q(_x()), s(_x()), atol=1e-5)
