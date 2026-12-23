"""A6.1b: spike_density policy, per-point spike counts taken from the networks, and the title rule."""
import numpy as np
import pytest
import torch

from avrlm.mapping.foveation import _key, choose, parent_ij, parent_scores
from avrlm.models.pointnet2_snn import PointNet2SNN
from avrlm.models.twins import make_q2_twin
from scripts.a6_spikes import SpikeTap, verdict


def test_spike_density_ranks_by_mean_count_then_points():
    # cells A (2 points, mean 1), B (1 point, mean 2), C (3 points, mean 1)
    xyz = np.array([[1.1, 1.1, 0], [1.2, 1.2, 0], [2.1, 1.1, 0], [3.1, 1.1, 0], [3.2, 1.1, 0], [3.3, 1.1, 0]], float)
    spk = np.array([0.0, 2.0, 2.0, 1.0, 1.0, 1.0])
    uk, sig = parent_scores(xyz, np.zeros(6, np.int64), np.ones(6), spikes=spk)
    cell = lambda i: _key(parent_ij(xyz[i:i + 1, :2]))[0]
    assert set(choose(uk, sig, "spike_density", 1 / 3)) == {cell(2)}
    assert set(choose(uk, sig, "spike_density", 2 / 3)) == {cell(2), cell(3)}     # tie A/C: C has more points


@pytest.mark.parametrize("q2", [False, True])
def test_tap_gives_one_count_per_point_and_leaves_output_alone(q2):
    torch.manual_seed(0)
    m = PointNet2SNN(npoints=(64, 16, 4), radii_m=(0.3, 0.6, 1.2), k=8, coord_scale_m=1.0,
                     widths=((8, 8, 16), (16, 16, 32), (32, 32, 64)), fp_widths=((32, 32), (16, 16), (16, 16)),
                     threshold=0.2, chunk=64, spike_levels=3)
    x = torch.rand(1, 4, 256) * 2 - 1
    if q2:
        m = make_q2_twin(m, 3)
        with torch.no_grad():
            for _ in range(60):                           # sets the learned steps and settles the BN statistics
                m(x)                                      # (after one pass every activation is 0 in eval mode)
    m.eval()
    m.infer_T = 1
    with torch.no_grad():
        ref = m(x)
        tap = SpikeTap(m)
        assert torch.equal(ref, m(x))
        sa, fp = tap.per_point()
    for v in (sa, fp):
        assert v.shape == (256,) and v.min() >= 0 and v.max() <= 3 + 1e-4 and v.max() > 0
    counts = tap.fp / tap.scale[1]
    assert torch.allclose(counts, counts.round(), atol=1e-4)   # whole counts 0..3 before averaging


def _g(spike, semantic, nearest, q2):
    return {k: {"0.1": v, "0.2": v} for k, v in
            dict(spike_density=spike, semantic=semantic, nearest=nearest, q2_density=q2).items()}


def test_title_rule():
    assert verdict(_g(0.80, 0.86, 0.34, 0.70)) == "spike-driven"
    assert verdict(_g(0.80, 0.86, 0.34, 0.76)) == "activation-guided"
    assert verdict(_g(0.80, 0.86, 0.34, 0.95)) == "activation-guided"
    assert verdict(_g(0.70, 0.86, 0.34, 0.70)) == "network-guided"        # too far below semantic
    assert verdict(_g(0.40, 0.45, 0.34, 0.10)) == "network-guided"        # not clearly better than nearest
    g = _g(0.80, 0.86, 0.34, 0.70)
    g["spike_density"]["0.2"] = 0.5                                        # must hold at both budgets
    assert verdict(g) == "network-guided"
