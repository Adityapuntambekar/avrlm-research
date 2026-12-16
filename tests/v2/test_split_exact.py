"""split_spiking_inputs is an exact rewrite: same outputs as the original PointNet2SNN (and its ANN
twin) at every T, and afterwards only cached layers multiply analog values."""
import copy

import pytest
import torch

from avrlm.energy import CONSTANTS, CONSTANTS_INT8, EnergyMeter
from avrlm.models.pointnet2_snn import PointNet2SNN, split_spiking_inputs
from avrlm.models.twins import make_ann_twin


def _model():
    torch.manual_seed(0)
    m = PointNet2SNN(npoints=(64, 16, 4), radii_m=(0.3, 0.6, 1.2), k=8, coord_scale_m=1.0,
                     widths=((8, 8, 16), (16, 16, 32), (32, 32, 64)), fp_widths=((32, 32), (16, 16), (16, 16)),
                     threshold=0.3, chunk=64).eval()
    for mod in m.modules():                       # non-trivial BN statistics
        if isinstance(mod, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)):
            mod.running_mean.uniform_(-0.2, 0.2)
            mod.running_var.uniform_(0.5, 1.5)
            mod.weight.data.uniform_(0.5, 1.5)
            mod.bias.data.uniform_(-0.2, 0.2)
    return m


def _x():
    g = torch.Generator().manual_seed(1)
    x = torch.rand(2, 4, 256, generator=g) * 2 - 1
    x[:, 3] = x[:, 3].abs()
    return x


@pytest.mark.parametrize("T", [1, 2, 4])
def test_split_outputs_identical(T):
    m = _model()
    m.infer_T = T
    s = split_spiking_inputs(copy.deepcopy(m))
    x = _x()
    with torch.no_grad():
        a, b = m(x), s(x)
    assert torch.allclose(a, b, atol=1e-5, rtol=0), (a - b).abs().max()


def test_split_twin_identical():
    m = _model()
    s = split_spiking_inputs(copy.deepcopy(m))
    x = _x()
    with torch.no_grad():
        assert torch.allclose(make_ann_twin(m)(x), make_ann_twin(s)(x), atol=1e-5, rtol=0)


def _report(model, T, **kw):
    model.infer_T = T
    meter = EnergyMeter(model)
    with torch.no_grad():
        model(_x())
    rep = meter.report(**kw)
    meter.detach()
    return rep


def test_split_only_cached_layers_multiply():
    s = split_spiking_inputs(_model())
    rep = _report(s, 4)
    syn = [l for l in rep["layers"] if l.get("type") in ("Conv1d", "Conv2d")]
    analog = [l for l in syn if l["input"] != "spikes"]
    assert analog and all(l["timesteps"] == 1 and l["input"] == "analog, static" for l in analog)
    assert all(l["timesteps"] == 4 for l in syn if l["input"] == "spikes" and l["layer"] != "head")
    assert rep["totals"]["mean_firing_rate"] > 0.01          # spikes really flow
    orig = _report(_model(), 4)
    assert rep["totals"]["snn_mac"] < 0.2 * orig["totals"]["snn_mac"]


def test_blend_macs_counted():
    m = _model()
    rep = _report(m, 2)
    blends = [l for l in rep["layers"] if l["type"] == "Blend"]
    assert len(blends) == 3
    # last FP level blends 16 channels (fp_widths[1][-1]) onto all 256 points, 3 neighbours
    last = [l for l in blends if l["layer"] == "fp_blend.2"][0]
    assert last["ann_mac"] == 16 * 256 * 3 and last["snn_mac"] == 2 * 16 * 256 * 3
    assert rep["totals"]["snn_mac_parameter_free"] == sum(l["snn_mac"] for l in blends)


def test_int8_pricing_same_counts_lower_energy():
    m = _model()
    r32, r8 = _report(m, 4), _report(m, 4, constants=CONSTANTS_INT8)
    for key in ("snn_mac", "snn_ac", "snn_neuron_updates", "ann_mac"):
        assert r32["totals"][key] == r8["totals"][key]
    assert r8["totals"]["ann_energy_mem_pJ"] < r32["totals"]["ann_energy_mem_pJ"]
    assert r8["totals"]["snn_energy_mem_pJ"] < r32["totals"]["snn_energy_mem_pJ"]
    assert _report(m, 4, constants=CONSTANTS)["totals"] == r32["totals"]


def test_nonzero_input_ops_counts_relu_sparsity():
    twin = make_ann_twin(_model())
    rep = _report(twin, 1)
    t = rep["totals"]
    assert 0 < t["nonzero_input_ops"] < t["ann_mac"]       # ReLU zeros are skipped, nothing more


def test_weight_reuse_scales_only_weight_reads():
    m = _model()
    base = _report(m, 2)["totals"]
    assert _report(m, 2, weight_reads_per_op=1.0)["totals"] == base
    r = _report(m, 2, weight_reads_per_op=0.25)["totals"]
    k = CONSTANTS["E_SRAM32_pJ"]
    assert abs((base["snn_energy_mem_pJ"] - r["snn_energy_mem_pJ"]) - 0.75 * k * base["snn_weight_reads"]) < 1e-3 * base["snn_energy_mem_pJ"]
    assert abs((base["ann_energy_mem_pJ"] - r["ann_energy_mem_pJ"]) - 0.75 * k * base["ann_mac"]) < 1e-3 * base["ann_energy_mem_pJ"]
    assert r["snn_energy_ops_pJ"] == base["snn_energy_ops_pJ"]
