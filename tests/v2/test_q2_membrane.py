"""2-bit ANN twin (LSQAct), the T=1 membrane-in-register option, the per-part energy split, and the
relative firing-penalty target."""
import copy

import pytest
import torch
import torch.nn as nn

from avrlm.energy import CONSTANTS, CONSTANTS_INT8, EnergyMeter
from avrlm.models.pointnet2_snn import PointNet2SNN, split_spiking_inputs
from avrlm.models.twins import LSQAct, make_q2_twin
from avrlm.train import RatePenalty


def _snn(threshold=0.5, levels=3):
    torch.manual_seed(0)
    return PointNet2SNN(npoints=(64, 16, 4), radii_m=(0.3, 0.6, 1.2), k=8, coord_scale_m=1.0,
                        widths=((8, 8, 16), (16, 16, 32), (32, 32, 64)), fp_widths=((32, 32), (16, 16), (16, 16)),
                        threshold=threshold, chunk=64, spike_levels=levels)


def _x():
    return torch.rand(2, 4, 256, generator=torch.Generator().manual_seed(1)) * 2 - 1


def test_lsq_outputs_four_levels_and_trains_scale():
    torch.manual_seed(0)
    q = LSQAct(3)
    x = torch.randn(4, 8, 50, requires_grad=True)
    y = q(x)
    c = y / q.scale
    assert bool(q.initialised)
    assert torch.allclose(c, torch.round(c), atol=1e-5) and set(torch.round(c).unique().tolist()) == {0, 1, 2, 3}
    y.sum().backward()
    assert q.scale.grad is not None and q.scale.grad.abs() > 0 and x.grad.abs().sum() > 0


def test_meter_prices_scaled_counts_as_accumulates():
    q = LSQAct(3)
    with torch.no_grad():
        q.scale.fill_(0.37)
    q.initialised.fill_(True)
    conv = nn.Conv1d(5, 7, 1, bias=False)
    net = nn.Sequential(q, conv)
    x = torch.rand(1, 5, 30) * 1.5
    c = torch.clamp(torch.round(x / 0.37), 0, 3)
    meter = EnergyMeter(net)
    with torch.no_grad():
        net(x)
    t = meter.report()["totals"]
    assert t["snn_mac"] == 0 and t["snn_ac"] == pytest.approx(float(c.sum()) * 7, rel=1e-4)
    meter.detach()
    meter = EnergyMeter(conv)                             # no LSQAct: the same values are analog
    with torch.no_grad():
        conv(c * 0.37)
    t = meter.report()["totals"]
    assert t["snn_ac"] == 0 and t["snn_mac"] == 5 * 7 * 30


def test_q2_twin_split_is_exact_and_all_hidden_inputs_are_counts():
    q2 = make_q2_twin(_snn(), 3).train()
    q2(_x())                                              # initialise the steps
    q2.eval()
    torch.backends.cudnn.allow_tf32 = False
    with torch.no_grad():
        ref = q2(_x())
        split = split_spiking_inputs(copy.deepcopy(q2)).eval()
        meter = EnergyMeter(split)
        out = split(_x())
    assert torch.allclose(ref, out, atol=1e-4)
    rep = meter.report()
    analog = [l["layer"] for l in rep["layers"] if l.get("input", "").startswith("analog")]
    # only the xyz/intensity (geometry) parts stay analog: 3 SA first layers + the last FP skip
    assert len(analog) <= 4
    assert rep["totals"]["snn_neuron_updates"] == 0


def test_parts_sum_to_totals_and_membrane_option():
    m = split_spiking_inputs(_snn(threshold=0.2)).eval()
    m.infer_T = 1
    meter = EnergyMeter(m)
    with torch.no_grad():
        m(_x())
    for k in (CONSTANTS, CONSTANTS_INT8):
        t = meter.report(constants=k)["totals"]
        assert sum(t["parts_pJ"]["snn"].values()) == pytest.approx(t["snn_energy_mem_pJ"], rel=1e-9)
        assert sum(t["parts_pJ"]["ann"].values()) == pytest.approx(t["ann_energy_mem_pJ"], rel=1e-9)
        r = meter.report(constants=k, membrane_in_register=True)["totals"]
        kk = dict(CONSTANTS, **k)
        assert t["snn_energy_mem_pJ"] - r["snn_energy_mem_pJ"] == pytest.approx(
            kk["E_SRAM32_pJ"] * t["snn_membrane_accesses"], rel=1e-9)
        assert r["parts_pJ"]["snn"]["membrane_sram"] == 0 and r["ann_energy_mem_pJ"] == t["ann_energy_mem_pJ"]
    meter.detach()
    m.infer_T = 2
    meter = EnergyMeter(m)
    with torch.no_grad():
        m(_x())
    with pytest.raises(ValueError):
        meter.report(membrane_in_register=True)


def test_relative_penalty_calibrates_then_targets_fewer_spikes():
    m = _snn(threshold=0.05, levels=1).train()
    pen = RatePenalty(m, weight=1.0, target=0.125, relative=0.2, calib_batches=2)
    rates = []
    for _ in range(2):
        m(_x())
        loss, _ = pen()
        rates.append(loss)
        assert loss.item() == 0.0                        # no penalty while calibrating
    assert torch.is_tensor(pen.target)
    m(_x())
    loss, rate = pen()
    assert loss.item() > 0                               # same input, same rate > 0.8 x itself
    assert float(pen.target.mean()) == pytest.approx(0.8 * rate, rel=0.05)
